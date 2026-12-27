"""Released suites must keep regenerating: pinned rows of every frozen suite version.

``tests/data/frozen_fingerprints.json`` holds about 25 stratified rows of each
released suite version (Identifiability 1.0.0 and 1.1.0, RegimeSwitch,
Continuous and Generic 1.0.0), recorded by
``scripts/fingerprint_frozen_suites.py`` from the md5-verified release files.
Each row is regenerated here with the current package. Its portable summary
(shapes, intervention, query, RNG-only metadata) must match on every platform.
Its exact column hashes must match only where they were recorded: float
results differ in the last bit between CPUs and library builds, and CI runs
macOS arm64 as well as x86 runners. ``DOTIME_FINGERPRINT_EXACT=1`` or ``=0``
forces the exact check on or off.

A failure here means a default code path no longer regenerates a released
suite. If the change is intended, rerun the script and review the diff.
"""

from __future__ import annotations

import copy
import json
import os
import re
import warnings
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

from dotime import _fingerprint, _release_io
from dotime._build import episode_specs, make_episode
from dotime._fingerprint import (
    machine_record,
    portable_summary,
    reference_env,
    row_hashes,
    summary_mismatches,
)

_ROOT = Path(__file__).resolve().parents[1]
_DATA = json.loads((_ROOT / "tests" / "data" / "frozen_fingerprints.json").read_text())
_REGENERATE = "python scripts/fingerprint_frozen_suites.py"
_LAPTOP = _ROOT / "results" / "reference" / "claim_check_2026-12" / "laptop_regeneration.json"

# The v1 row schema, spelled out so that a change to _release_io._COLUMNS
# fails here instead of silently re-pinning.
V1_COLUMNS = (
    "scm_id",
    "structure",
    "tier",
    "n_vars",
    "length",
    "x_obs",
    "x_int",
    "intervention_json",
    "query_target",
    "query_time",
    "y_true",
    "metadata_json",
)
SCHEMA2_COLUMNS = (*V1_COLUMNS, "obs_times", "obs_mask")

# Columns that may differ from the release, and the versions where they may.
_DOCUMENTED = {
    "metadata_json": None,
    "x_obs": {"dot-Identifiability-v1-1.0.0"},
    "structure": {"dot-Identifiability-v1-1.0.0"},
}


def _exact() -> bool:
    """Whether to compare exact row hashes in this environment.

    Returns:
        The ``DOTIME_FINGERPRINT_EXACT`` override when set, else whether this
        environment equals the recorded ``reference_env``.
    """
    flag = os.environ.get("DOTIME_FINGERPRINT_EXACT")
    if flag is None:
        return reference_env() == _DATA["reference_env"]
    if flag not in ("0", "1"):
        pytest.fail(f"DOTIME_FINGERPRINT_EXACT must be 0 or 1, got {flag!r}")
    return flag == "1"


def test_fingerprints_cover_every_released_version() -> None:
    """Every frozen version is pinned, with the v1 columns and only documented differences."""
    assert sorted(_DATA["versions"]) == [
        "dot-Continuous-v1-1.0.0",
        "dot-ContinuousIrregular-v1-1.0.0",
        "dot-Generic-100k-1.0.0",
        "dot-Identifiability-v1-1.0.0",
        "dot-Identifiability-v1-1.1.0",
        "dot-Identifiability-v1-1.2.0",
        "dot-Observed-v1-1.0.0",
        "dot-RegimeSwitch-v1-1.0.0",
        "dot-RegimeSwitch-v1-1.1.0",
        "dot-SeasonalTrend-v1-1.0.0",
        "dot-Wide-v1-1.0.0",
    ]
    assert tuple(_DATA["columns"]) == V1_COLUMNS
    for key, version in _DATA["versions"].items():
        assert len(version["rows"]) >= 12, key
        for row in version["rows"]:
            # Schema-2 suites (irregular grids, observation masks) add two columns.
            assert tuple(row["hashes"]) in (V1_COLUMNS, SCHEMA2_COLUMNS), key
            for col, ok in row["release_match"].items():
                versions = _DOCUMENTED.get(col, set())
                allowed = versions is None or key in versions
                assert ok or allowed, f"{key} row {row['idx']}: undocumented {col} difference"


def test_specs_rebuilt_from_the_release_configs_equal_the_pinned_ones() -> None:
    """The committed YAMLs and build_release's seed rule still describe the releases.

    The pinned seeds were read from the release manifests, so this also checks
    the derivation base seed + 1000 * (position + 1).
    """
    for key, version in _DATA["versions"].items():
        cfg_all = yaml.safe_load((_ROOT / "scripts" / version["config"]).read_text())
        names = list(cfg_all["suites"])
        seed = int(cfg_all["seed"]) + 1000 * (names.index(version["suite"]) + 1)
        assert seed == version["suite_seed"], key
        cfg = cfg_all["suites"][version["suite"]]
        assert cfg["version"] == version["version"], key
        specs = episode_specs(cfg, seed, 1.0)
        assert len(specs) == version["n_episodes"], key
        for row in version["rows"]:
            assert json.loads(json.dumps(specs[row["idx"]])) == row["spec"], (key, row["idx"])


@pytest.mark.parametrize("key", sorted(_DATA["versions"]))
def test_pinned_rows_regenerate(key: str) -> None:
    """Regenerate every pinned row: portable summaries always, exact hashes where recorded.

    Args:
        key: Suite version, e.g. ``"dot-Continuous-v1-1.0.0"``.
    """
    exact = _exact()
    summary_problems: list[str] = []
    hash_problems: list[str] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # handled SCM divergence
        for row in _DATA["versions"][key]["rows"]:
            ep = make_episode(row["spec"])
            cols = _release_io._episode_to_row(ep)
            # A schema-2 suite is written with obs_times and obs_mask for every
            # row, None where an episode records neither, so pad to the pinned
            # column set before hashing.
            pinned = tuple(row["hashes"])
            assert set(cols) <= set(pinned), f"{key} row {row['idx']}: columns {tuple(cols)}"
            cols = {c: cols.get(c) for c in pinned}
            assert tuple(cols) in (V1_COLUMNS, SCHEMA2_COLUMNS), (
                f"{key} row {row['idx']}: columns {tuple(cols)}"
            )
            summary_problems += summary_mismatches(
                row["portable"], portable_summary(ep), path=f"row {row['idx']}"
            )
            if exact:
                hashes = row_hashes(cols)
                hash_problems += [
                    f"row {row['idx']} {col}" for col in pinned if hashes[col] != row["hashes"][col]
                ]
    assert not summary_problems, (
        f"{key}: regenerated rows no longer match their portable summaries "
        f"(rerun `{_REGENERATE}` only if intended):\n" + "\n".join(summary_problems[:20])
    )
    assert not hash_problems, (
        f"{key}: regenerated columns differ from the pinned hashes in the reference "
        f"environment (rerun `{_REGENERATE}` only if intended): {hash_problems[:20]}"
    )


def test_row_hashes_are_type_driven_and_match_a_parquet_round_trip(tmp_path: Path) -> None:
    """A row written to parquet and read back hashes exactly like the row in memory."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        row = _release_io._episode_to_row(
            make_episode({"kind": "generic", "idx": 0, "seed": 7, "T": 40})
        )
    pq.write_table(pa.table({c: [row[c]] for c in row}), tmp_path / "row.parquet")
    table = pq.read_table(tmp_path / "row.parquet")
    back = {c: table.column(c)[0].as_py() for c in table.column_names}
    assert row_hashes(back) == row_hashes(row)
    # Integer lists and float lists with equal values must not collide, nor
    # bool masks with 0/1 integer lists, and a missing schema-2 column hashes.
    assert row_hashes({"a": [1, 2]})["a"] != row_hashes({"a": [1.0, 2.0]})["a"]
    assert row_hashes({"m": [True, False]})["m"] != row_hashes({"m": [1, 0]})["m"]
    assert (
        row_hashes({"obs_times": None})["obs_times"] != row_hashes({"obs_times": []})["obs_times"]
    )
    with pytest.raises(TypeError, match="flag"):
        row_hashes({"flag": True})


def test_summary_mismatches_tolerates_rounding_only() -> None:
    """Floats may differ within the tolerance; integers, keys and strings may not."""
    stored = {"a": [1.234568, 2], "b": "x", "c": {"d": None}}
    assert summary_mismatches(stored, {"a": [1.2345678, 2], "b": "x", "c": {"d": None}}) == []
    assert summary_mismatches(stored, {"a": [1.3, 2], "b": "x", "c": {"d": None}})
    assert summary_mismatches(stored, {"a": [1.234568, 3], "b": "x", "c": {"d": None}})
    assert summary_mismatches(stored, {"a": [1.234568, 2], "b": "y", "c": {"d": None}})
    assert summary_mismatches(stored, {"a": [1.234568, 2], "b": "x", "c": {}})
    assert summary_mismatches({"n": 1}, {"n": True}) == ["summary.n: 1 != True"]


_CPUINFO = """\
processor\t: 0
model name\t: Example CPU 9000
physical id\t: 0
core id\t\t: 0

processor\t: 1
model name\t: Example CPU 9000
physical id\t: 0
core id\t\t: 1

processor\t: 2
model name\t: Example CPU 9000
physical id\t: 0
core id\t\t: 0

processor\t: 3
model name\t: Example CPU 9000
physical id\t: 0
core id\t\t: 1
"""


def test_machine_record_reads_the_processor_cores_memory_and_chassis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two hardware threads of one core count as one core, and the chassis gets its name.

    Args:
        monkeypatch: Replaces the reader of system files and the count of logical processors.
    """
    files = {
        "/proc/cpuinfo": _CPUINFO,
        "/proc/meminfo": "MemTotal:       16000000 kB\nMemFree:         1000000 kB\n",
        "/sys/class/dmi/id/chassis_type": "10\n",
    }
    monkeypatch.setattr(_fingerprint, "_read_text", files.get)
    monkeypatch.setattr(_fingerprint.os, "cpu_count", lambda: 4)
    assert machine_record() == {
        "processor": "Example CPU 9000",
        "physical_cores": 2,
        "logical_cpus": 4,
        "memory_gb": 16.4,
        "chassis_type": 10,
        "chassis": "notebook",
    }


def test_machine_record_holds_none_where_the_platform_exposes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the Linux system files the record keeps its keys and invents no value.

    Args:
        monkeypatch: Makes every system file unreadable and the processor name empty.
    """
    monkeypatch.setattr(_fingerprint, "_read_text", lambda path: None)
    monkeypatch.setattr(_fingerprint.platform, "processor", lambda: "")
    record = machine_record()
    assert record["logical_cpus"] == os.cpu_count()
    del record["logical_cpus"]
    assert record == {
        "processor": None,
        "physical_cores": None,
        "memory_gb": None,
        "chassis_type": None,
        "chassis": None,
    }


def test_machine_record_reads_three_system_files_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Records are published, so the machine is described from files without a host or account.

    Args:
        monkeypatch: Puts a reader that notes every path in front of the real one.
    """
    asked: list[str] = []
    read = _fingerprint._read_text

    def spy(path: str) -> str | None:
        """Note the path of a read and pass it on.

        Args:
            path: Absolute path of the system file.

        Returns:
            What the real reader returns.
        """
        asked.append(path)
        return read(path)

    monkeypatch.setattr(_fingerprint, "_read_text", spy)
    record = machine_record()
    assert asked == ["/proc/cpuinfo", "/proc/meminfo", "/sys/class/dmi/id/chassis_type"]
    assert set(record) == {
        "processor",
        "physical_cores",
        "logical_cpus",
        "memory_gb",
        "chassis_type",
        "chassis",
    }
    json.dumps(record)


# Five versions predate metadata keys that the package writes now, so their
# metadata_json differs on every row. The six later versions carry the keys.
_EARLIER_VERSIONS = {
    "dot-Identifiability-v1-1.0.0",
    "dot-Identifiability-v1-1.1.0",
    "dot-RegimeSwitch-v1-1.0.0",
    "dot-Continuous-v1-1.0.0",
    "dot-Generic-100k-1.0.0",
}


# The first release of dot-Identifiability-v1 differs in two more columns. The
# record's README states the numbers of matching episodes, so they are pinned.
_FIRST_RELEASE_MATCHES = {"x_obs": 3087, "structure": 9450}
# The versions that were released when the record was written.
_N_RECORDED_VERSIONS = 11


def _laptop_record() -> dict:
    """Read the stored record of the full regeneration.

    Returns:
        The parsed record.

    Raises:
        pytest.skip.Exception: Where the folder of reference results is absent.
            A missing record inside that folder is a failure, not a skip.
    """
    if not _LAPTOP.parents[1].is_dir():
        pytest.skip("results/reference/ ships with the repository, not the sdist")
    return json.loads(_LAPTOP.read_text())


def test_the_laptop_record_regenerates_every_episode_and_column_of_its_versions() -> None:
    """Each recorded version covers every episode and every column of its pinned release."""
    record = _laptop_record()
    # A later release is not in the record until someone repeats the full run,
    # which takes more than an hour. The test therefore asks that every recorded
    # version is a pinned one, and that none of the first eleven is lost.
    assert set(record["versions"]) <= set(_DATA["versions"])
    assert len(record["versions"]) >= _N_RECORDED_VERSIONS
    assert record["unexplained_differences"] == 0
    assert record["workers"] >= 1
    assert record["machine"]["processor"]
    assert record["machine"]["chassis"] in _LAPTOP_CHASSIS
    for key, version in record["versions"].items():
        pinned = _DATA["versions"][key]
        # The same released bytes as the pinned rows, and every episode of them.
        assert version["shard_md5"] == pinned["shard_md5"], key
        assert version["n_rows"] == pinned["n_episodes"], key
        assert version["seconds"] > 0, key
        # Every column that the release stores is counted, the two of schema 2 included.
        # The order of the keys carries no meaning, so the names are compared as a set.
        assert set(version["rows_matching_release"]) == set(pinned["rows"][0]["hashes"]), key
        for col, matching in version["rows_matching_release"].items():
            if col == "metadata_json" and key in _EARLIER_VERSIONS:
                assert matching == 0, key
            elif key in (_DOCUMENTED.get(col) or set()):
                assert matching == _FIRST_RELEASE_MATCHES[col], f"{key}: {col}"
            else:
                assert matching == version["n_rows"], f"{key}: undocumented {col} difference"


# The names that the package gives to the chassis types of a laptop. A convertible
# is a laptop whose screen folds back. A tablet and a detachable are not laptops.
_LAPTOP_CHASSIS = {"portable", "laptop", "notebook", "sub notebook", "convertible"}

# What may stand in a published record. Every key is pinned, and the texts on known
# differences must be the pinned ones. Every other value has a fixed type or form.
# Eight of them are text that the machine or a build chooses: the two version
# strings of the record, the four values of the environment, and the names of the
# processor and of the chassis. These are scanned for a path, an account at a host
# and a network address in their usual spellings.
#
# The limit of the check: a host or an account that stands alone as a plain word
# passes wherever a form admits a word. That is the case in the name of the
# processor, in the tail of a version string, in the platform and in the
# capability. An address in a spelling that the scan does not know passes too,
# and so does a name that is hidden in a number or in a checksum. The reader of
# the machine takes its values from three system files, from the processor
# count of the interpreter and, where the first file cannot be read or has no
# ``model name`` line, from ``platform.processor()``. A test above watches the
# file reader of the module, which opens these three files and no other. None
# of the five sources holds a host or an account.
_RECORD_KEYS = {
    "generated_by",
    "package_version",
    "env",
    "python",
    "workers",
    "machine",
    "known_differences",
    "unexplained_differences",
    "versions",
}
_MACHINE_KEYS = {
    "processor",
    "physical_cores",
    "logical_cpus",
    "memory_gb",
    "chassis_type",
    "chassis",
}
_VERSION_KEYS = {
    "suite",
    "version",
    "config",
    "suite_seed",
    "n_rows",
    "shard_md5",
    "rows_matching_release",
    "seconds",
}
# Forms wide enough for other platforms and builds: "2.10.0+rocm7.1" and
# "2.11.0rc1" are releases of torch, and "FreeBSD-amd64" is a platform.
_RELEASE_FORM = re.compile(r"\d+(\.\d+)+[\w.+-]*")
_ENV_FORMS = {
    "platform": re.compile(r"[A-Za-z]\w*-\w+"),
    "torch": _RELEASE_FORM,
    "numpy": _RELEASE_FORM,
    "cpu_capability": re.compile(r"[A-Za-z0-9_ ]+"),
}
_MD5_FORM = re.compile(r"[0-9a-f]{32}")
_OTHER_CHASSIS = re.compile(r"SMBIOS chassis type \d+")
# The spellings that the scan knows, in the order of the lines of the pattern.
# A line can hold several alternatives, and one sentence covers two lines:
# a slash that opens a word, a doubled slash as in a URL or a share, a step up
# or into the current folder, a tilde, a backslash and a shell variable.
# Two slashes with a name between them, as in a relative path. The "w/" of a
# processor name has one slash and passes.
# An account at a host, with or without a dot in the name of the host. A
# frequency after the at sign, as in "CPU@1.80GHz", names no host.
# Four numbers of at most three digits that a full stop, a hyphen or an
# underscore joins, as an IPv4 address and a host name made from one have.
# Three or more groups of hexadecimal digits that colons join, as an IPv6
# address has, and six pairs that colons or hyphens join, as a hardware
# address has.
# A name of three or more labels that full stops join and that each open with
# a letter, as a host with its domain has. "rocm7.1" has a label that opens
# with a digit and passes.
# A name with a port, and an assignment as a shell writes it.
# The check errs on the side of a false alarm, and each alarm needs a look by a
# person before a record is published. Three spellings of a processor name that
# is no address fail the scan: a list of models between slashes, as some
# virtual machines write it, a slash after a space, and a tilde before a speed.
# So does a local version label of three words. The forms above are narrower
# than what every system writes, too: a platform of Cygwin or MSYS, a platform
# without a machine name and a version with an epoch fail them.
_PATH_OR_ADDRESS = re.compile(
    r"(?<![\w/.~-])/[\w.-]+|//|\.\.?/|~|\\|\$\w"
    r"|[\w.-]+/[\w.-]+/"
    r"|[\w.+-]+@(?!\d+(?:\.\d+)?[GMk]?Hz\b)[\w-]"
    r"|(?<!\d)\d{1,3}(?:[._-]\d{1,3}){3}(?!\d)"
    r"|[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{0,4}){2,}"
    r"|(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}"
    r"|[A-Za-z][\w-]*(?:\.[A-Za-z][\w-]*){2,}"
    r"|[\w-]+:\d{2,5}\b|="
)


def _is_count(value: object) -> bool:
    """Say whether a value is a whole number and not a truth value.

    Args:
        value: A parsed JSON value.

    Returns:
        True for an ``int`` that is not a ``bool``.
    """
    return type(value) is int


def _privacy_faults(record: dict) -> list[str]:
    """List what a record of the full regeneration holds beyond the published form.

    The comparison with the host name of the machine that runs the test is left
    out on purpose. It would fail by accident on a machine that is itself called
    "notebook", and it would test nothing on any other machine than the one that
    wrote the record.

    Args:
        record: The parsed record.

    Returns:
        One line per fault. An empty list means that every key is a published
        one, every value has its type or form, and no text that the machine
        or a build chooses holds a path, an account at a host or a network
        address in a spelling that the scan knows.
    """
    faults: list[str] = []

    def need(condition: bool, what: str) -> None:
        """Note a fault where a condition does not hold.

        Args:
            condition: What the published form requires.
            what: The name of the fault.
        """
        if not condition:
            faults.append(what)

    if set(record) != _RECORD_KEYS:
        return [f"keys of the record: {sorted(set(record) ^ _RECORD_KEYS)}"]
    need(record["generated_by"] == "scripts/fingerprint_frozen_suites.py --full", "generated_by")
    need(record["known_differences"] == _DATA["known_differences"], "texts on known differences")
    need(_is_count(record["workers"]), "type of workers")
    need(_is_count(record["unexplained_differences"]), "type of unexplained_differences")
    # A form alone admits an address: "192.0.2.31" has the form of a release.
    # Every text that the machine or a build chooses is therefore scanned too.
    scanned: dict[str, object] = {key: record[key] for key in ("python", "package_version")}
    for key in ("python", "package_version"):
        need(isinstance(record[key], str) and bool(_RELEASE_FORM.fullmatch(record[key])), key)

    env = record["env"]
    if not isinstance(env, dict) or set(env) != set(_ENV_FORMS):
        faults.append("keys of the environment")
    else:
        scanned |= {f"env.{key}": value for key, value in env.items()}
        for key, form in _ENV_FORMS.items():
            need(isinstance(env[key], str) and bool(form.fullmatch(env[key])), f"form of env.{key}")

    machine = record["machine"]
    if not isinstance(machine, dict) or set(machine) != _MACHINE_KEYS:
        faults.append("keys of the machine")
    else:
        for key in ("physical_cores", "logical_cpus", "chassis_type"):
            need(machine[key] is None or _is_count(machine[key]), f"type of machine.{key}")
        need(machine["memory_gb"] is None or type(machine["memory_gb"]) in (int, float), "memory")
        chassis = machine["chassis"]
        named = chassis in _fingerprint._CHASSIS_TYPES.values()
        other = isinstance(chassis, str) and bool(_OTHER_CHASSIS.fullmatch(chassis))
        need(chassis is None or named or other, "name of the chassis")
        processor = machine["processor"]
        need(processor is None or isinstance(processor, str), "type of the processor name")
        scanned |= {"the processor name": processor, "the name of the chassis": chassis}
    for where, text in scanned.items():
        if isinstance(text, str):
            need(not _PATH_OR_ADDRESS.search(text), f"path or address in {where}")
            # A slash of another alphabet would pass the scan, and the system files hold none.
            need(text.isascii(), f"a character beyond ASCII in {where}")

    versions = record["versions"]
    if not isinstance(versions, dict):
        return [*faults, "type of versions"]
    for name, version in versions.items():
        if not isinstance(version, dict) or set(version) != _VERSION_KEYS:
            faults.append(f"{name}: keys of the version")
            continue
        pinned = _DATA["versions"].get(name)
        if pinned is None or name != f"{version['suite']}-{version['version']}":
            faults.append(f"{name}: not a released version")
            continue
        need(version["config"] == pinned["config"], f"{name}: config")
        need(version["suite_seed"] == pinned["suite_seed"], f"{name}: seed")
        need(_is_count(version["suite_seed"]), f"{name}: type of the seed")
        need(_is_count(version["n_rows"]), f"{name}: type of n_rows")
        need(type(version["seconds"]) in (int, float), f"{name}: type of seconds")
        shards, counts = version["shard_md5"], version["rows_matching_release"]
        if not isinstance(shards, dict) or not isinstance(counts, dict):
            faults.append(f"{name}: type of the shards or the counts")
            continue
        need(set(shards) == set(pinned["shard_md5"]), f"{name}: names of the shards")
        need(
            all(isinstance(v, str) and _MD5_FORM.fullmatch(v) for v in shards.values()),
            f"{name}: checksums",
        )
        need(set(counts) == set(pinned["rows"][0]["hashes"]), f"{name}: names of the columns")
        need(all(_is_count(v) for v in counts.values()), f"{name}: type of the counts")
    return faults


def test_the_laptop_record_names_no_host_account_or_path() -> None:
    """The record is public and holds only published keys, fixed forms and a clean processor name."""
    assert _privacy_faults(_laptop_record()) == []


@pytest.mark.parametrize(
    ("where", "value"),
    [
        ("", {"host": "example-host"}),
        ("", {"generated_by": "scripts/fingerprint_frozen_suites.py --full on example-host"}),
        ("", {"workers": "example-host"}),
        ("", {"python": "example-host"}),
        ("known_differences", {"x_obs": "see the notes of example"}),
        ("machine", {"node": "example-host"}),
        ("machine", {"chassis": "notebook of example"}),
        ("machine", {"physical_cores": "example-host"}),
        ("machine", {"chassis_type": ["example-host"]}),
        ("machine", {"processor": "Example CPU at /data/users/example"}),
        ("machine", {"processor": "Example CPU at example-host:/srv/data"}),
        ("machine", {"processor": "Example CPU, see file:///srv/example"}),
        ("machine", {"processor": "Example CPU of ~example/build"}),
        ("machine", {"processor": "Example CPU at ../../srv/example"}),
        ("machine", {"processor": "Example CPU on //server/share"}),
        ("machine", {"processor": "Example CPU at C:/Users/example"}),
        ("machine", {"processor": "Example CPU at C:\\Users\\example"}),
        ("machine", {"processor": "Example CPU of someone@example.org"}),
        ("machine", {"processor": "Example CPU at 192.0.2.17"}),
        ("machine", {"processor": "Example CPU at 192.0.2.17."}),
        ("machine", {"processor": "Example CPU at ip-192-0-2-17"}),
        ("machine", {"processor": "Example CPU at 2001:db8::8a2e:370:7334"}),
        ("machine", {"processor": "Example CPU at 00:00:5e:00:53:af"}),
        ("machine", {"processor": "Example CPU of someone@example-host"}),
        ("machine", {"processor": "Example CPU at srv/data/example"}),
        ("machine", {"processor": "Example CPU at ./srv/example"}),
        ("machine", {"processor": "Example CPU at $HOME/example"}),
        ("machine", {"processor": "Example CPU of node.cluster.example"}),
        ("machine", {"processor": "Example CPU at example-host:8022"}),
        ("machine", {"processor": "Example CPU USER=example"}),
        ("machine", {"processor": "Example CPU at \u2215srv\u2215example"}),
        ("env", {"numpy": "2.4.2+srv.data.example"}),
        ("", {"python": "192.0.2.31"}),
        ("", {"package_version": "198.51.100.5"}),
        ("env", {"torch": "2.10.0+198.51.100.5"}),
        ("env", {"numpy": "192.0.2.31"}),
        ("env", {"platform": "Linux-x86_64-example-host"}),
        ("env", {"user": "example"}),
        ("env", {"torch": "/srv/example/torch"}),
        ("versions/dot-Wide-v1-1.0.0", {"host": "example-host"}),
        ("versions/dot-Wide-v1-1.0.0", {"config": "/tmp/build/release_config_wide.yaml"}),
        ("versions/dot-Wide-v1-1.0.0", {"suite_seed": "example-host"}),
        ("versions/dot-Wide-v1-1.0.0", {"seconds": "example-host"}),
        ("versions/dot-Wide-v1-1.0.0", {"shard_md5": {"shard-0000.parquet": "example-host"}}),
        ("versions/dot-Wide-v1-1.0.0/rows_matching_release", {"x_obs": "example-host"}),
    ],
)
def test_the_privacy_check_of_the_laptop_record_can_fail(where: str, value: dict) -> None:
    """A host, an account, a path or an address in a place that the check covers is a fault.

    Args:
        where: Path of keys to the object that is changed, joined by slashes. Empty for the top.
        value: Keys and values that are written into that object.
    """
    record = copy.deepcopy(_laptop_record())
    target = record
    for key in filter(None, where.split("/")):
        target = target[key]
    target.update(value)
    assert _privacy_faults(record) != []


@pytest.mark.parametrize(
    ("where", "value"),
    [
        ("machine", {"processor": "Intel(R) Core(TM) i7-8565U CPU @ 1.80GHz"}),
        ("machine", {"processor": "AMD Ryzen 7 7840HS w/ Radeon 780M Graphics"}),
        ("machine", {"processor": "Example CPU X-1000@2.7GHz"}),
        ("machine", {"chassis": "convertible", "chassis_type": 31}),
        (
            "machine",
            {"processor": None, "physical_cores": None, "chassis": None, "chassis_type": None},
        ),
        ("machine", {"chassis": "SMBIOS chassis type 35", "chassis_type": 35}),
        ("env", {"torch": "2.10.0+rocm7.1"}),
        ("env", {"torch": "2.11.0rc1", "numpy": "2.5.0.dev0"}),
        ("env", {"platform": "FreeBSD-amd64", "cpu_capability": "NO AVX"}),
        ("", {"python": "3.15.0a2", "workers": 4}),
    ],
)
def test_the_privacy_check_accepts_other_machines_and_builds(where: str, value: dict) -> None:
    """A record of another machine, platform or build of torch is no false alarm.

    Args:
        where: Path of keys to the object that is changed, joined by slashes. Empty for the top.
        value: Keys and values that are written into that object.
    """
    record = copy.deepcopy(_laptop_record())
    target = record
    for key in filter(None, where.split("/")):
        target = target[key]
    target.update(value)
    assert _privacy_faults(record) == []

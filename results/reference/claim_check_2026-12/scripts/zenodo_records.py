#!/usr/bin/env python
"""What does Zenodo hold for every released suite version?

The paper prints one digital object identifier (DOI) per suite and calls it a concept DOI.
It also says that every suite carries Croissant metadata. Both statements are about the
archive and not about this repository. This script asks the public interface of Zenodo for
the record of every released version in the registry of the package. It stores the DOI of
the version, the concept DOI, the version label, the files with their checksums and the
day of the request.

The script stops without writing in six cases. A concept DOI differs from the DOI of the
registry. The DOI of a version equals the concept DOI. A version label differs from the
registered version. A record lacks ``manifest.json`` or ``croissant.json``. The checksum of
a shard differs from the checksum that ``tests/data/frozen_fingerprints.json`` pins. The
number of versions differs from the number of pinned versions. The checksum gate ties the
archived bytes to the rows that the tests regenerate.

The record says that every Zenodo record holds a Croissant file. It does not say that the
file is complete. The README of this folder lists what the files lack.

The script needs network access and reads no target. Run it from the repository root with
``PYTHONPATH=src``. It takes a few seconds::

    python results/reference/claim_check_2026-12/scripts/zenodo_records.py
"""

from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone
from typing import Any

from claim_check import OUT

from dotime.benchmarks import _SUITE_REGISTRY, SuiteMetadata

FINGERPRINTS = OUT.parents[2] / "tests" / "data" / "frozen_fingerprints.json"
REQUIRED_FILES = ("manifest.json", "croissant.json")
TIMEOUT_SECONDS = 30


def require(condition: bool, message: str) -> None:
    """Stop the run if a gate does not hold.

    An ``assert`` vanishes under ``python -O``, and a record that is written past a failed
    gate is worse than no record.

    Args:
        condition: The gate.
        message: What failed, as the exit message.

    Raises:
        SystemExit: If the condition is false.
    """
    if not condition:
        raise SystemExit(message)


def fetch_record(meta: SuiteMetadata) -> dict[str, Any]:
    """Ask Zenodo for the public record of one suite version.

    Args:
        meta: Registry entry of the version, which holds the record id.

    Returns:
        The record as Zenodo describes it.

    Raises:
        urllib.error.URLError: If Zenodo does not answer.
        ValueError: If the answer is not a JSON object.
    """
    # The loader of the package reads the same address, so the script sees what a user gets.
    with urllib.request.urlopen(meta.zenodo_files_url, timeout=TIMEOUT_SECONDS) as response:
        record = json.loads(response.read().decode())
    if not isinstance(record, dict):
        raise ValueError(f"Zenodo record {meta.zenodo_record_id} is not a JSON object")
    return record


def describe(meta: SuiteMetadata, concept_doi: str, pinned: dict[str, str]) -> dict[str, Any]:
    """Compare one archived version with the registry and with the pinned checksums.

    Args:
        meta: Registry entry of the version.
        concept_doi: DOI that the registry holds for the suite.
        pinned: Checksum of every shard of this version, by file name.

    Returns:
        The record id, the DOI of the version, the concept DOI, the version label, the
        number of shards and the files with their checksums and sizes.

    Raises:
        SystemExit: If the archive disagrees with the registry or with a pinned checksum,
            or if a required file is missing.
    """
    record = fetch_record(meta)
    key = f"{meta.name}-{meta.version}"
    files = {
        entry["key"]: {"md5": entry["checksum"].removeprefix("md5:"), "bytes": entry["size"]}
        for entry in record["files"]
    }
    require(record["conceptdoi"] == concept_doi, f"{key}: {record['conceptdoi']} != {concept_doi}")
    require(record["doi"] != concept_doi, f"{key}: the DOI of the version is the concept DOI")
    require(
        record["metadata"]["version"] == meta.version, f"{key}: {record['metadata']['version']}"
    )
    for name in REQUIRED_FILES:
        require(name in files, f"{key}: the record holds no {name}")
    archived = {name: entry["md5"] for name, entry in files.items() if name.endswith(".parquet")}
    require(archived == pinned, f"{key}: the shards on Zenodo are not the pinned ones")
    return {
        "record_id": meta.zenodo_record_id,
        "version": meta.version,
        "doi": record["doi"],
        "concept_doi": record["conceptdoi"],
        "n_shards": len(archived),
        "files": dict(sorted(files.items())),
    }


def main() -> None:
    """Describe every released version and write the record.

    Raises:
        SystemExit: If a gate fails. Nothing is written then.
    """
    pinned = json.loads(FINGERPRINTS.read_text())["versions"]
    suites: dict[str, Any] = {}
    for name, current in _SUITE_REGISTRY.items():
        versions = [current.version, *[version for version, _ in current.prior_versions]]
        described = [
            describe(
                current.for_version(version), current.doi, pinned[f"{name}-{version}"]["shard_md5"]
            )
            for version in versions
        ]
        suites[name] = {"concept_doi": current.doi, "versions": described}
        print(f"{name}: concept DOI {current.doi}, versions {versions}")
    n_versions = sum(len(suite["versions"]) for suite in suites.values())
    require(n_versions == len(pinned), f"{n_versions} versions on Zenodo, {len(pinned)} pinned")
    out = {
        "generated_by": "results/reference/claim_check_2026-12/scripts/zenodo_records.py",
        "source": "https://zenodo.org/api/records/<record id>",
        # An archive can gain versions, so the record says on which day it was read.
        "retrieved_utc": datetime.now(timezone.utc).date().isoformat(),
        "n_suites": len(suites),
        "n_versions": n_versions,
        "suites": suites,
    }
    (OUT / "zenodo_records.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print(f"wrote {OUT / 'zenodo_records.json'}: {len(suites)} suites, {n_versions} versions")


if __name__ == "__main__":
    main()

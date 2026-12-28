#!/usr/bin/env python
"""What does Zenodo hold for every released suite version?

The paper prints one digital object identifier (DOI) per suite and calls it a concept DOI.
It also cites Croissant for the metadata of the suites. Both statements are about what is
published and not about this repository. This script asks the public interface of Zenodo for
the record of every released version in the registry of the package. It stores the DOI of
the version, the concept DOI, the version label, the files with their checksums and the
day of the request. It also reads the ``manifest.json`` of each of these records and
compares the checksums that the manifest lists with the checksums that Zenodo reports for
the shards.

A concept DOI names every record that was published under it, also one that the registry
never used. The script therefore asks Zenodo for the whole list of every concept DOI and
stores the records outside the registry next to the registered ones, with their label, their
day of publication and whether their shards are those of the registered record of the same
label.

The script stops without writing in twelve cases. A released version has no pinned
fingerprints. A concept DOI differs from the DOI of the registry. The DOI of a version
equals the concept DOI. A version label differs from the registered version. A registered
record lacks ``manifest.json`` or ``croissant.json``. The shards of a registered record are
not the ones that ``tests/data/frozen_fingerprints.json`` pins, by name and by checksum. The
manifest that was read does not have the checksum that Zenodo reports for it. A manifest
does not list every shard of its record with the checksum of the archive. The number of
episodes that a manifest lists differs from the number in the registry. The number of
versions differs from the number of pinned versions. The list of a concept DOI does not hold
every record that Zenodo counts for it. A registered record is not in the list of its
concept DOI. The checksum gates tie the archived bytes to the rows that the tests
regenerate. A Zenodo record without a version label would stop the script too, with a
``KeyError`` and not with one of the messages of the script.

The record says that every registered Zenodo record holds a Croissant file. It does not say
that the file is complete. The README of this folder lists what the files lack.

The script needs network access and reads no target. Run it from the repository root with
``PYTHONPATH=src``. It takes seconds, or minutes where requests over IPv6 stall::

    python results/reference/claim_check_2026-12/scripts/zenodo_records.py
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from typing import Any

from claim_check import OUT

from dotime.benchmarks import _SUITE_REGISTRY, SuiteMetadata

FINGERPRINTS = OUT.parents[2] / "tests" / "data" / "frozen_fingerprints.json"
REQUIRED_FILES = ("manifest.json", "croissant.json")
MANIFEST_URL = "https://zenodo.org/api/records/{record_id}/files/manifest.json/content"
# Zenodo answers a request without an account with at most 25 records per page.
CONCEPT_URL = "https://zenodo.org/api/records?q=conceptrecid:{concept_id}&all_versions=true&size=25"
ADDED_FILES = ("README.md", "croissant.json", "manifest.json")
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


def read_manifest(record_id: str, md5: str, archived: dict[str, str]) -> dict[str, Any]:
    """Read the manifest of one archived version and compare its checksums with the archive.

    The paper calls the manifest checksummed. A file of that name in the record would not
    show it, so the script reads the file itself.

    Args:
        record_id: Zenodo record of the version.
        md5: Checksum that Zenodo reports for the manifest.
        archived: Checksum that Zenodo reports for every shard, by file name.

    Returns:
        The number of shards and of episodes that the manifest lists, and whether it lists
        every shard of the record with the checksum of the archive.

    Raises:
        SystemExit: If the file that Zenodo serves is not the one that its record describes.
        urllib.error.URLError: If Zenodo does not answer.
    """
    url = MANIFEST_URL.format(record_id=record_id)
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        raw = response.read()
    require(hashlib.md5(raw).hexdigest() == md5, f"record {record_id}: not the archived manifest")
    shards = json.loads(raw)["shards"]
    listed = {shard["file"]: shard["md5"] for shard in shards}
    return {
        "n_shards_listed": len(listed),
        "n_episodes_listed": sum(int(shard["n_episodes"]) for shard in shards),
        "lists_every_shard_with_its_archived_md5": listed == archived,
    }


def describe(meta: SuiteMetadata, concept_doi: str, pinned: dict[str, str]) -> dict[str, Any]:
    """Compare one archived version with the registry and with the pinned checksums.

    Args:
        meta: Registry entry of the version.
        concept_doi: DOI that the registry holds for the suite.
        pinned: Checksum of every shard of this version, by file name.

    Returns:
        The record id, the DOI of the version, the concept DOI, the version label, the
        number of shards, what the manifest lists and the files with their checksums and
        sizes.

    Raises:
        SystemExit: If the archive disagrees with the registry or with a pinned checksum,
            or if a required file is missing. Also if the manifest that was read does not
            have the checksum of the archive, does not list every shard with the checksum
            of the archive, or lists another number of episodes than the registry.
        urllib.error.URLError: If Zenodo does not answer.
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
    manifest = read_manifest(str(meta.zenodo_record_id), files["manifest.json"]["md5"], archived)
    require(
        manifest["lists_every_shard_with_its_archived_md5"],
        f"{key}: the manifest does not list every shard with the checksum of the archive",
    )
    require(manifest["n_episodes_listed"] == meta.n_episodes, f"{key}: episodes of the manifest")
    return {
        "record_id": meta.zenodo_record_id,
        "version": meta.version,
        "doi": record["doi"],
        "concept_doi": record["conceptdoi"],
        "n_shards": len(archived),
        "manifest": manifest,
        "files": dict(sorted(files.items())),
    }


def records_of_the_concept(concept_doi: str) -> list[dict[str, Any]]:
    """Ask Zenodo for every public record under one concept DOI.

    Args:
        concept_doi: Concept DOI of a suite. Its last part is the number that Zenodo
            searches by.

    Returns:
        The records as Zenodo describes them, in the order of their numbers, which is the
        order of their creation.

    Raises:
        SystemExit: If the answer does not hold every record that Zenodo counts.
        urllib.error.URLError: If Zenodo does not answer.
    """
    url = CONCEPT_URL.format(concept_id=concept_doi.rsplit(".", 1)[1])
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        hits = json.loads(response.read().decode())["hits"]
    # A second page of the answer would go unread, so one page must hold them all.
    require(
        len(hits["hits"]) == hits["total"],
        f"{concept_doi}: Zenodo counts {hits['total']} records, the answer holds {len(hits['hits'])}",
    )
    return sorted(hits["hits"], key=lambda record: int(record["id"]))


def outside_the_registry(record: dict[str, Any], described: list[dict[str, Any]]) -> dict[str, Any]:
    """Describe a record under a concept DOI that the registry does not list.

    Args:
        record: The record as Zenodo describes it.
        described: The registered versions of the same suite, as :func:`describe` returns them.

    Returns:
        The record id, the DOI, the version label, the day of publication, the number of
        shards and which of the three files beside the shards the record holds. Also the
        registered record with the same version label, if there is one, and whether the
        shards of the two are equal by name and checksum.
    """
    files = {entry["key"]: entry["checksum"].removeprefix("md5:") for entry in record["files"]}
    shards = {name: md5 for name, md5 in files.items() if name.endswith(".parquet")}
    label = record["metadata"]["version"]
    twin = next((version for version in described if version["version"] == label), None)
    twin_shards = {
        name: entry["md5"]
        for name, entry in (twin["files"] if twin else {}).items()
        if name.endswith(".parquet")
    }
    return {
        "record_id": str(record["id"]),
        "doi": record["doi"],
        "version": label,
        "published": record["metadata"]["publication_date"],
        "n_shards": len(shards),
        "holds": [name for name in ADDED_FILES if name in files],
        "registered_record_of_the_same_label": twin["record_id"] if twin else None,
        "shards_equal_that_record": shards == twin_shards if twin else None,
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
        for version in versions:
            # A plain lookup below would stop with a KeyError and no word on the cause.
            require(f"{name}-{version}" in pinned, f"{name}-{version}: no pinned fingerprints")
        described = [
            describe(
                current.for_version(version), current.doi, pinned[f"{name}-{version}"]["shard_md5"]
            )
            for version in versions
        ]
        registered = {str(version["record_id"]) for version in described}
        listed = records_of_the_concept(current.doi)
        require(
            registered <= {str(record["id"]) for record in listed},
            f"{name}: a registered record is not under the concept DOI {current.doi}",
        )
        others = [
            outside_the_registry(record, described)
            for record in listed
            if str(record["id"]) not in registered
        ]
        suites[name] = {
            "concept_doi": current.doi,
            "versions": described,
            "records_outside_the_registry": others,
        }
        print(
            f"{name}: concept DOI {current.doi}, versions {versions}, {len(others)} other record(s)"
        )
    n_versions = sum(len(suite["versions"]) for suite in suites.values())
    n_others = sum(len(suite["records_outside_the_registry"]) for suite in suites.values())
    require(n_versions == len(pinned), f"{n_versions} versions on Zenodo, {len(pinned)} pinned")
    out = {
        "generated_by": "results/reference/claim_check_2026-12/scripts/zenodo_records.py",
        "source": "https://zenodo.org/api/records/<record id>",
        "source_of_the_lists": "https://zenodo.org/api/records?q=conceptrecid:<concept id>&all_versions=true",
        # An archive can gain versions, so the record says on which day it was read.
        "retrieved_utc": datetime.now(timezone.utc).date().isoformat(),
        "n_suites": len(suites),
        "n_versions": n_versions,
        "n_records_under_the_concept_dois": n_versions + n_others,
        "n_records_outside_the_registry": n_others,
        "suites": suites,
    }
    (OUT / "zenodo_records.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print(
        f"wrote {OUT / 'zenodo_records.json'}: {len(suites)} suites, {n_versions} versions, "
        f"{n_others} records outside the registry"
    )


if __name__ == "__main__":
    main()

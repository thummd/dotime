#!/usr/bin/env python
"""What do the released Croissant files lack?

Every released suite version carries a ``croissant.json``. This script compares each file
with version 1.0 of the Croissant specification and hands it to ``mlcroissant``, the Python
library of the Croissant project. For every version it stores which properties are present
at the level of the dataset, of the files and of the fields, and what the library reports.

The script reads each ``croissant.json`` from its Zenodo record, because a copy from the
mirror can differ from the archive in a line of text. It reads the column names from the
first shard in ``$DOTIME_CACHE`` or ``~/.cache/dotime``. Both files must have the checksum
that ``zenodo_records.json`` holds, so ``zenodo_records.py`` runs first.

The Hugging Face Hub generates a Croissant description of its own for every mirrored suite.
The script stores what each of these descriptions declares, which columns it describes and
whether the library accepts it.

The script imports nothing from the package and reads no target. It needs network access, a
cached copy of every released version, ``mlcroissant`` and ``pyarrow``::

    python results/reference/claim_check_2026-12/scripts/croissant_check.py
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import urllib.request
from datetime import datetime, timezone
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import mlcroissant as mlc
import pyarrow as pa
import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parents[1]
SPECIFICATION = "http://mlcommons.org/croissant/1.0"
# Section "Dataset-level Information" of the specification: the list "Required", and
# ``distribution``, whose presence the section "Modified and Added Properties" requires.
REQUIRED = (
    "@context",
    "@type",
    "conformsTo",
    "description",
    "license",
    "name",
    "url",
    "creator",
    "datePublished",
    "distribution",
)
# Table of the section "FileObject", and ``md5``, which the context of the specification
# defines next to ``sha256``.
FILE_PROPERTIES = ("name", "contentUrl", "contentSize", "encodingFormat", "sha256", "md5")
PREFIXES = ("", "sc:", "cr:", "dct:")
FILE_URL = "https://zenodo.org/api/records/{record_id}/files/croissant.json/content"
# The mirror of a suite is the dataset repository of the same name on the Hugging Face Hub.
MIRROR_URL = "https://huggingface.co/api/datasets/thummd/{suite}/croissant"
TIMEOUT_SECONDS = 30


def value(node: dict[str, Any], name: str) -> Any:
    """Read a property of a node of JSON-LD (JSON for Linked Data) under any of the usual prefixes.

    Args:
        node: A JSON-LD object.
        name: Name of the property without a prefix.

    Returns:
        The value, or ``None`` if the node has no such property or holds ``null`` for it.
    """
    for prefix in PREFIXES:
        if node.get(prefix + name) is not None:
            return node[prefix + name]
    return None


def as_list(entry: Any) -> list[Any]:
    """Return a JSON-LD value as a list, because one value may stand without brackets.

    Args:
        entry: A value, a list of values or ``None``.

    Returns:
        The values as a list.
    """
    if entry is None:
        return []
    return entry if isinstance(entry, list) else [entry]


def validate(document: dict[str, Any]) -> dict[str, Any]:
    """Hand one document to the library.

    Args:
        document: The JSON-LD document.

    Returns:
        ``loads`` says whether the library accepts the document. ``errors`` and
        ``warnings`` hold what its validation lists. ``stopped_with`` replaces both when
        the library stops with another error.
    """
    try:
        dataset = mlc.Dataset(jsonld=copy.deepcopy(document))
    except mlc.ValidationError as error:
        errors: list[str] = []
        warnings: list[str] = []
        current = errors
        for line in str(error).splitlines():
            if "warning(s)" in line:
                current = warnings
            elif line.strip().startswith("-"):
                current.append(line.strip().lstrip("- ").strip())
        return {"loads": False, "errors": sorted(errors), "warnings": sorted(warnings)}
    except Exception as error:
        # On a context without the standard entries the library stops with an error of its
        # own and lists nothing. The record keeps the message, because a user sees it too.
        return {"loads": False, "stopped_with": f"{type(error).__name__}: {error}"}
    # An accepted document can still carry warnings, which the library keeps with the metadata.
    warnings = sorted(str(warning) for warning in dataset.metadata.ctx.issues.warnings)
    return {"loads": True, "errors": [], "warnings": warnings}


def md5_of(path: Path) -> str:
    """Compute the md5 checksum of a file without loading it at once.

    Args:
        path: The file.

    Returns:
        The checksum as hexadecimal text.
    """
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def shard_schema(folder: Path, archived: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Read the columns of the first cached shard of one released version.

    Args:
        folder: Cached folder of the version.
        archived: Entry of the version in ``zenodo_records.json``.

    Returns:
        The column names in the order of the file, and the names of the columns that hold a
        list in every row. A description must mark such a column as repeated.

    Raises:
        SystemExit: If the cached shard is not the archived one.
        IndexError: If the folder holds no shard.
    """
    shard = sorted(folder.glob("shard-*.parquet"))[0]
    require(
        md5_of(shard) == archived["files"][shard.name]["md5"], f"{shard}: not the archived shard"
    )
    schema = pq.read_schema(shard)
    is_list = (pa.types.is_list, pa.types.is_large_list, pa.types.is_fixed_size_list)
    return list(schema.names), [f.name for f in schema if any(test(f.type) for test in is_list)]


def check_mirror(suite: str, columns: list[str]) -> dict[str, Any]:
    """Describe the Croissant description that the Hugging Face Hub generates for one suite.

    The Hub writes this description from the files of a repository. It describes the latest
    state of the mirror, so the comparison uses the columns of the current version.

    Args:
        suite: Name of the suite, which is the name of its repository on the Hub.
        columns: Column names of a shard of the current version.

    Returns:
        The version of the specification that the description declares, the required
        properties that are missing, the number of fields, the columns of a shard that no
        field describes, and the report of the library.

    Raises:
        urllib.error.URLError: If the Hub does not answer.
    """
    with urllib.request.urlopen(
        MIRROR_URL.format(suite=suite), timeout=TIMEOUT_SECONDS
    ) as response:
        document = json.loads(response.read())
    record_sets = as_list(value(document, "recordSet"))
    fields = [field for record_set in record_sets for field in as_list(value(record_set, "field"))]
    # The Hub names a field after its record set and its column, joined by a slash.
    described = {str(field.get("@id")).rsplit("/", 1)[-1] for field in fields}
    return {
        "conforms_to": value(document, "conformsTo"),
        "required_missing": [name for name in REQUIRED if value(document, name) is None],
        "n_fields": len(fields),
        "columns_without_a_field": [name for name in columns if name not in described],
        "mlcroissant_report": validate(document),
    }


def check_version(folder: Path, archived: dict[str, Any], standard_context: dict[str, Any]) -> dict:
    """Compare the Croissant file of one released version with the specification.

    Args:
        folder: Cached folder of the version, for the column names of a shard.
        archived: Entry of the version in ``zenodo_records.json``.
        standard_context: The JSON-LD context that the library writes.

    Returns:
        The presence of the properties at the level of the dataset, of the files and of the
        fields, and the columns of a shard that no field describes. ``mlcroissant_reports``
        holds two reports of the library. The first is for the file as released. The second
        is for the file with the standard context and the declaration of conformance added.

    Raises:
        SystemExit: If a file that the script reads is not the archived one.
        urllib.error.URLError: If Zenodo does not answer.
    """
    archived_md5 = archived["files"]["croissant.json"]["md5"]
    url = FILE_URL.format(record_id=archived["record_id"])
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        raw = response.read()
    require(hashlib.md5(raw).hexdigest() == archived_md5, f"{folder.name}: not the archived file")
    document = json.loads(raw)
    files = as_list(value(document, "distribution"))
    record_sets = as_list(value(document, "recordSet"))
    fields = [field for record_set in record_sets for field in as_list(value(record_set, "field"))]
    columns, list_columns = shard_schema(folder, archived)
    described = [str(field.get("@id") or value(field, "name")) for field in fields]
    repeated = [
        name for name, field in zip(described, fields, strict=True) if value(field, "repeated")
    ]
    with_context = {**document, "@context": standard_context, "conformsTo": SPECIFICATION}
    return {
        "md5": archived_md5,
        "context_entries": sorted(document["@context"]),
        "dataset": {
            "required_present": [name for name in REQUIRED if value(document, name) is not None],
            "required_missing": [name for name in REQUIRED if value(document, name) is None],
            "cite_as": value(document, "citeAs") is not None,
        },
        "files": {
            "n": len(files),
            "n_with": {
                name: sum(value(entry, name) is not None for entry in files)
                for name in FILE_PROPERTIES
            },
            "n_with_identifier": sum("@id" in entry for entry in files),
            # A key that holds ``null`` states nothing, but a reader of the file sees the key.
            "n_with_null_content_size": sum(
                "contentSize" in entry and entry["contentSize"] is None for entry in files
            ),
            "encoding_formats": sorted({str(value(entry, "encodingFormat")) for entry in files}),
        },
        "fields": {
            "n": len(fields),
            "n_with_type": sum("@type" in field for field in fields),
            "n_with_source": sum(value(field, "source") is not None for field in fields),
            "data_types": sorted({str(value(field, "dataType")) for field in fields}),
            "n_columns_of_a_shard": len(columns),
            "columns_without_a_field": [name for name in columns if name not in described],
            # The specification marks a field with several values per record as repeated.
            "list_columns_described_as_one_value": [
                name for name in list_columns if name in described and name not in repeated
            ],
        },
        "mlcroissant_reports": {
            "as_released": validate(document),
            "with_standard_context_and_conformance": validate(with_context),
        },
    }


def main() -> None:
    """Check the Croissant file of every released version and of every mirror, and write the record.

    Raises:
        SystemExit: If a file is not the archived one. Nothing is written then.
        IndexError: If the cache holds no shard of a released version.
        urllib.error.URLError: If Zenodo or the Hub does not answer.
    """
    # The library logs every warning a second time. The record already holds them.
    logging.getLogger("absl").setLevel(logging.ERROR)
    cache = Path(os.environ.get("DOTIME_CACHE") or Path.home() / ".cache" / "dotime")
    archive = json.loads((OUT / "zenodo_records.json").read_text())["suites"]
    # A minimal description, written by the library itself, carries its standard context.
    standard_context = mlc.Metadata(name="context").to_json()["@context"]
    versions: dict[str, Any] = {}
    mirrors: dict[str, Any] = {}
    for name, suite in archive.items():
        for entry in suite["versions"]:
            key = f"{name}-{entry['version']}"
            versions[key] = check_version(cache / key, entry, standard_context)
            missing = versions[key]["dataset"]["required_missing"]
            print(f"{key}: required and missing at the level of the dataset: {missing}")
        # The first entry of a suite is its current version, which the mirror serves.
        current = suite["versions"][0]
        mirrors[name] = check_mirror(
            name, shard_schema(cache / f"{name}-{current['version']}", current)[0]
        )
        accepted = mirrors[name]["mlcroissant_report"]["loads"]
        print(f"{name}: description of the mirror accepted by the library: {accepted}")
    out = {
        "generated_by": "results/reference/claim_check_2026-12/scripts/croissant_check.py",
        "specification": SPECIFICATION,
        "mlcroissant": package_version("mlcroissant"),
        "retrieved_utc": datetime.now(timezone.utc).date().isoformat(),
        # The media type under which the library reads a parquet file. A file that declares
        # another one is described and cannot be read.
        "media_type_of_parquet_in_the_library": str(mlc.EncodingFormat.PARQUET),
        "required_at_the_level_of_the_dataset": list(REQUIRED),
        "versions": versions,
        "mirror": {"source": MIRROR_URL.replace("{suite}", "<suite>"), "suites": mirrors},
    }
    (OUT / "croissant_check.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print(f"wrote {OUT / 'croissant_check.json'}: {len(versions)} versions")


if __name__ == "__main__":
    main()

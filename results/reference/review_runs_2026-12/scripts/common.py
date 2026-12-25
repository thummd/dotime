"""Paths, records and scoring rules shared by the review runs of December 2026.

The sign rule, the threshold of a false effect, the bootstrap seed and the
number of resamples come from the detection-power study and from the contrast
analysis that builds on it. They are imported, so a run here cannot drift from
the published numbers it is compared with.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
RECORDS = OUT.parent
ROOT = RECORDS.parents[1]
STUDY = RECORDS / "detection_power_2026-10"
for folder in (STUDY, RECORDS / "contrast_sign_2026-12"):
    sys.path.insert(0, str(folder / "scripts"))

from contrast_sign import Cells, correct, difference, load, rmse_difference  # noqa: E402
from detection_power import (  # noqa: E402
    BOOT_SEED,
    FALSE_EFFECT_THRESHOLD,
    N_BOOT,
    _ci,
    cell_metrics,
    sign_correct,
)

__all__ = [
    "BOOT_SEED",
    "FALSE_EFFECT_THRESHOLD",
    "N_BOOT",
    "OUT",
    "RECORDS",
    "ROOT",
    "STUDY",
    "Cells",
    "_ci",
    "attach",
    "cell_metrics",
    "compare",
    "correct",
    "difference",
    "interval",
    "load",
    "pool",
    "provenance",
    "rmse_difference",
    "sign_correct",
    "write_json",
]


def write_json(path: Path, value: Any) -> None:
    """Write a record as strict JSON.

    Args:
        path: Target file.
        value: A JSON-serialisable value without NaN or infinity.

    Raises:
        ValueError: If the value holds a non-finite float.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")
    print(f"wrote {path.name}")


def provenance(*packages: str) -> dict[str, str]:
    """Commit and package versions of a run, without host names or paths.

    Args:
        *packages: Distribution names to record next to the defaults.

    Returns:
        Version strings by name.
    """
    from importlib.metadata import version

    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    names = ("numpy", "torch", *packages)
    return {
        "code_commit": commit,
        "python": platform.python_version(),
        **{n: version(n) for n in names},
    }


def attach(data: dict[str, Cells], path: Path, columns: Mapping[str, tuple[str, str]]) -> None:
    """Add the predictions of one run to the study's cells, episode by episode.

    Args:
        data: ``{structure: {estimator: columns}}`` from :func:`load`, extended
            in place.
        path: Parquet file with ``scm_id``, ``structure`` and prediction columns.
        columns: ``{estimator: (column at the value, column at the factual
            value)}``.

    Raises:
        ValueError: If the file does not cover the same episodes of a structure
            as the study.
    """
    frame = pd.read_parquet(path).sort_values("scm_id", kind="stable")
    for structure, g in frame.groupby("structure", observed=True, sort=False):
        cells = data[str(structure)]
        base = cells["NaiveOLS"]
        if not np.array_equal(base["scm_id"], g["scm_id"].to_numpy()):
            raise ValueError(f"{path.name}: other episodes than the study on {structure}")
        for name, (at_value, at_reference) in columns.items():
            cells[name] = {
                "scm_id": base["scm_id"],
                "pred": g[at_value].to_numpy(dtype=np.float32),
                "pred_ref": g[at_reference].to_numpy(dtype=np.float32),
                "y_true": base["y_true"],
                "y_obs": base["y_obs"],
            }


def pool(data: Mapping[str, Cells], structures: tuple[str, ...], names: tuple[str, ...]) -> Cells:
    """Concatenate some structures for some estimators.

    Args:
        data: ``{structure: {estimator: columns}}``.
        structures: Structures to pool.
        names: Estimators to keep. Each must be present on every structure.

    Returns:
        ``{estimator: columns}`` over the pooled episodes.
    """
    return {
        e: {c: np.concatenate([data[s][e][c] for s in structures]) for c in data[structures[0]][e]}
        for e in names
    }


def compare(cells: Cells, a: str, b: str) -> dict[str, Any]:
    """Every paired difference between two estimators on one set of episodes.

    Args:
        cells: ``{estimator: columns}``.
        a: First estimator.
        b: Second estimator.

    Returns:
        ``effect_sign`` and ``contrast_sign`` on the scored episodes,
        ``effect_calls`` (the share of episodes with a predicted effect of at
        least the threshold, which is the false-effect rate where the true
        effect is zero) and ``effect_rmse`` on all episodes. Each holds both
        values, their difference and its 95% interval. The two sign scores are
        absent where no episode is scored.
    """
    pair = {a: cells[a], b: cells[b]}
    out: dict[str, Any] = {}
    for score in ("effect", "contrast"):
        ok = correct(pair, score)
        if ok[a].size:
            out[f"{score}_sign"] = difference(ok[a], ok[b])
    calls = {
        e: np.abs(c["pred"] - c["pred_ref"]) >= FALSE_EFFECT_THRESHOLD for e, c in pair.items()
    }
    out["effect_calls"] = difference(calls[a], calls[b])
    out["effect_rmse"] = rmse_difference(pair, a, b)
    return out


def interval(d: Mapping[str, Any], points: bool = False) -> str:
    """A difference with its interval, for the Markdown tables.

    Args:
        d: Output of :func:`difference` or :func:`rmse_difference`.
        points: Show percentage points with one decimal.

    Returns:
        For example ``+0.105 [+0.054, +0.154]``.
    """
    lo, hi = d["ci95"]
    if points:
        return f"{100 * d['diff']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
    return f"{d['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}]"

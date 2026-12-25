#!/usr/bin/env python
"""Paired intervals for the sign of an estimator's own contrast.

The official effect-sign score compares ``pred(v) - y_obs`` with
``y_true - y_obs``. An estimator that predicts a level from the rows before the
onset is therefore charged twice: for the direction of its effect and for its
error on the factual level at the query. The contrast
``pred(v) - pred(a_ref)``, with ``a_ref`` the factual treatment at the onset,
drops the second term. The detection-power study already stores the sign
accuracy of the contrast per cell (``contrast_sign_acc``), but its paired
intervals cover the official score only. This script adds the intervals for the
contrast from the same per-episode predictions, with the same bootstrap.

Two gates run first and are asserted. The per-cell scores must equal those of
the study's ``ident_v1_2.json``, and the intervals of the official score must
equal the stored ones, so that the new intervals differ from them only in the
quantity that is scored.

The script also records why a constant forecast exceeds one half on the
official score: the factual treatment moves the factual level and the effect in
opposite directions.

Exploratory: the predictions of the study were known when this script was
written. Run from the repository root with ``PYTHONPATH=src``::

    python results/reference/contrast_sign_2026-12/scripts/contrast_sign.py
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
STUDY = OUT.parent / "detection_power_2026-10"
# The study's conventions are imported, not copied, so that a validity mask or
# a bootstrap seed can never drift between the two records.
sys.path.insert(0, str(STUDY / "scripts"))
from detection_power import (  # noqa: E402
    BOOT_SEED,
    N_BOOT,
    _ci,
    cell_metrics,
    cross_structure_contrast,
    sign_correct,
)

REFERENCE = "NaiveOLS"
ESTIMATORS = ("BackDoorOLS", "IV2SLS", "FrontDoorOLS", "do-SVAR", "GraphRouter")
COLUMNS = ("pred", "pred_ref", "y_true", "y_obs")
Cells = dict[str, dict[str, np.ndarray]]


def load(path: Path) -> dict[str, Cells]:
    """Read the per-episode predictions as aligned arrays.

    Args:
        path: ``ident_v1_2_predictions.parquet`` of the study.

    Returns:
        ``{structure: {estimator: {column: array}}}``, every array sorted by
        ``scm_id`` so that two estimators of one structure are paired by row.

    Raises:
        ValueError: If two estimators of a structure cover different episodes.
    """
    frame = pd.read_parquet(path).sort_values("scm_id", kind="stable")
    out: dict[str, Cells] = {}
    for (s, e), g in frame.groupby(["structure", "estimator"], observed=True, sort=False):
        out.setdefault(str(s), {})[str(e)] = {
            "scm_id": g["scm_id"].to_numpy(),
            **{c: g[c].to_numpy(dtype=np.float32) for c in COLUMNS},
        }
    for s, cells in out.items():
        ids = cells[REFERENCE]["scm_id"]
        if not all(np.array_equal(ids, c["scm_id"]) for c in cells.values()):
            raise ValueError(f"{s}: the estimators do not cover the same episodes")
    return out


def pooled(data: Mapping[str, Cells]) -> Cells:
    """Concatenate the structures, estimator by estimator.

    Args:
        data: Output of :func:`load`.

    Returns:
        ``{estimator: {column: array}}`` over all episodes.
    """
    names = data[next(iter(data))]
    return {
        e: {c: np.concatenate([cells[e][c] for cells in data.values()]) for c in names[e]}
        for e in names
    }


def correct(cells: Cells, score: str) -> dict[str, np.ndarray]:
    """Per-episode correctness of every estimator on the scored episodes.

    Args:
        cells: One structure's columns by estimator.
        score: ``"effect"`` for the official score or ``"contrast"`` for the
            sign of the estimator's own contrast. A contrast of zero is an
            abstention and counts as wrong.

    Returns:
        ``{estimator: boolean array}`` over the episodes whose absolute effect
        reaches the scoring threshold.

    Raises:
        ValueError: If ``score`` is not one of the two.
    """
    out = {}
    for e, c in cells.items():
        valid, official = sign_correct(c["pred"], c["y_true"], c["y_obs"])
        if score == "effect":
            ok = official
        elif score == "contrast":
            ok = np.sign(c["pred"] - c["pred_ref"]) == np.sign(c["y_true"] - c["y_obs"])
        else:
            raise ValueError(f"unknown score {score!r}")
        out[e] = ok[valid]
    return out


def difference(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Paired difference of two accuracies with the study's bootstrap.

    Args:
        a: Correctness of the first estimator on the scored episodes.
        b: Correctness of the second on the same episodes.

    Returns:
        Number of episodes, both accuracies, their difference and its 95%
        interval over :data:`N_BOOT` resamples of the episodes.
    """
    n = a.size
    # The same generator call as in the study, so an interval of the official
    # score reproduces the stored one exactly.
    idx = np.random.default_rng(BOOT_SEED).integers(0, n, size=(N_BOOT, n))
    return {
        "n_scored": int(n),
        "a": float(a.mean()),
        "b": float(b.mean()),
        "diff": float(a.mean() - b.mean()),
        "ci95": _ci(a[idx].mean(axis=1) - b[idx].mean(axis=1)),
    }


def rmse_difference(cells: Cells, a: str, b: str) -> dict[str, Any]:
    """Paired difference of the effect RMSE of two estimators over all episodes.

    Args:
        cells: One structure's columns by estimator.
        a: First estimator.
        b: Second estimator.

    Returns:
        Both errors, their difference and its 95% interval over
        :data:`N_BOOT` resamples of the episodes.
    """
    sq = {
        e: ((c["pred"] - c["pred_ref"]) - (c["y_true"] - c["y_obs"])).astype(np.float64) ** 2
        for e, c in ((a, cells[a]), (b, cells[b]))
    }
    n = sq[a].size
    idx = np.random.default_rng(BOOT_SEED).integers(0, n, size=(N_BOOT, n))
    boot = np.sqrt(sq[a][idx].mean(axis=1)) - np.sqrt(sq[b][idx].mean(axis=1))
    rmse = {e: float(np.sqrt(v.mean())) for e, v in sq.items()}
    return {"n": int(n), "a": rmse[a], "b": rmse[b], "diff": rmse[a] - rmse[b], "ci95": _ci(boot)}


def constant_forecast(cells: Cells) -> dict[str, float]:
    """Why a forecast that never reads the treatment exceeds one half.

    The factual treatment of the onset step raises the factual level and lowers
    the effect of moving to the intervention value, or the reverse. A constant
    forecast at the pre-onset mean predicts an effect of the opposite sign to
    the deviation of the factual level, so it is right more often than not.

    Args:
        cells: Columns by estimator, with ``Mean`` as the pre-onset mean.

    Returns:
        Correlation of the deviation with the effect over the scored episodes,
        and the accuracy of the constant forecast.
    """
    c = cells["Mean"]
    valid, ok = sign_correct(c["pred"], c["y_true"], c["y_obs"])
    deviation = (c["y_obs"] - c["pred"])[valid].astype(np.float64)
    effect = (c["y_true"] - c["y_obs"])[valid].astype(np.float64)
    return {
        "n_scored": int(valid.sum()),
        "correlation": float(np.corrcoef(deviation, effect)[0, 1]),
        "mean_forecast_accuracy": float(ok[valid].mean()),
    }


def check_against_study(data: Mapping[str, Cells], study: dict[str, Any]) -> int:
    """Assert that this script reproduces every stored score and interval.

    Args:
        data: Output of :func:`load`.
        study: The study's ``ident_v1_2.json``.

    Returns:
        Number of values compared.

    Raises:
        AssertionError: If one of them differs.
    """
    n = 0
    keys = ("effect_sign_acc", "contrast_sign_acc", "effect_rmse", "effect_call_rate")
    for s, cells in (*data.items(), (None, pooled(data))):
        for e, c in cells.items():
            row = study["estimators"][e]
            want = row["pooled"] if s is None else row["per_structure"][s]
            got = cell_metrics(c["pred"], c["pred_ref"], c["y_true"], c["y_obs"])
            for k in keys:
                # The pooled RMSE sums in another order here, so it may move by
                # one float32 step. Every accuracy is a ratio of counts.
                tol = 1e-6 if k == "effect_rmse" else 0.0
                same = got[k] == want[k] or abs(got[k] - want[k]) <= tol
                assert same, f"{s} {e} {k}: {got[k]} against {want[k]}"
                n += 1
        if s is None or "vs_association" not in study["contrasts"][s]:
            continue
        ok = correct(cells, "effect")
        for e, stored in study["contrasts"][s]["vs_association"].items():
            got_diff = difference(ok[e], ok[REFERENCE])
            assert got_diff["diff"] == stored["diff"], (s, e, got_diff, stored)
            assert got_diff["ci95"] == stored["ci95"], (s, e, got_diff, stored)
            n += 2
    return n


def analyse(data: Mapping[str, Cells]) -> dict[str, Any]:
    """Score the contrast and compare it with the unadjusted regression.

    Args:
        data: Output of :func:`load`.

    Returns:
        Per structure and pooled: accuracy of both scores per estimator, the
        share of zero contrasts, paired differences to :data:`REFERENCE`, and
        the effect RMSE against a zero effect. Also the difference between the
        two graphs that differ in the hidden confounder only.
    """
    out: dict[str, Any] = {"structures": {}}
    by_score: dict[str, dict[str, dict[str, np.ndarray]]] = {"effect": {}, "contrast": {}}
    for s, cells in (*data.items(), ("pooled", pooled(data))):
        scored = {score: correct(cells, score) for score in by_score}
        for score, ok in scored.items():
            by_score[score][s] = ok
        rmse = {
            e: rmse_difference(cells, e, "Zero") for e in (REFERENCE, *ESTIMATORS) if e in cells
        }
        entry: dict[str, Any] = {"effect_rmse_vs_zero_effect": rmse}
        n = scored["effect"][REFERENCE].size
        entry["n_scored"] = int(n)
        if n:
            valid, _ = sign_correct(*(cells[REFERENCE][c] for c in ("pred", "y_true", "y_obs")))
            entry["accuracy"] = {
                e: {
                    "effect_sign": float(scored["effect"][e].mean()),
                    "contrast_sign": float(scored["contrast"][e].mean()),
                    "zero_contrast_frac": float(
                        np.mean((cells[e]["pred"] == cells[e]["pred_ref"])[valid])
                    ),
                }
                for e in cells
            }
            entry["vs_naive_ols"] = {
                e: {
                    f"{score}_sign": difference(ok[e], ok[REFERENCE])
                    for score, ok in scored.items()
                }
                for e in ESTIMATORS
            }
            entry["constant_forecast"] = constant_forecast(cells)
        out["structures"][s] = entry
    out["bi_variate_minus_bow_graph"] = {
        f"{score}_sign": cross_structure_contrast(ok["bi_variate"], ok["bow_graph"])[REFERENCE]
        for score, ok in by_score.items()
    }
    return out


def render(result: dict[str, Any]) -> str:
    """Markdown tables of the analysis.

    Args:
        result: Output of :func:`analyse`.

    Returns:
        The text of ``contrast_sign.md``.
    """

    def interval(d: dict[str, Any]) -> str:
        lo, hi = d["ci95"]
        return f"{d['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    lines = [
        "# Sign of the estimator's own contrast on dot-Identifiability-v1 1.2.0",
        "",
        "Written by `scripts/contrast_sign.py`. Paired bootstrap over the scored episodes, "
        f"{N_BOOT} resamples, seed {BOOT_SEED}. Exploratory.",
        "",
        "## Accuracy: official effect sign / contrast sign",
        "",
        "| Structure | Scored | NaiveOLS | do-SVAR | Router | BackDoorOLS | FrontDoorOLS | IV2SLS |",
        "|---|---|---|---|---|---|---|---|",
    ]
    order = (REFERENCE, "do-SVAR", "GraphRouter", "BackDoorOLS", "FrontDoorOLS", "IV2SLS")
    scored = {s: r for s, r in result["structures"].items() if "accuracy" in r}
    for s, r in scored.items():
        cells = [r["accuracy"][e] for e in order]
        lines.append(
            f"| {s} | {r['n_scored']} | "
            + " | ".join(f"{c['effect_sign']:.3f} / {c['contrast_sign']:.3f}" for c in cells)
            + " |"
        )
    lines += [
        "",
        "An estimator that declines a structure returns the pre-onset mean, so its contrast is "
        "zero and its contrast accuracy 0.",
        "",
        "## Difference to NaiveOLS",
        "",
        "| Structure | Estimator | Effect sign | Contrast sign |",
        "|---|---|---|---|",
    ]
    for s, r in scored.items():
        for e, d in r["vs_naive_ols"].items():
            if r["accuracy"][e]["zero_contrast_frac"] == 1.0:
                continue
            lines.append(
                f"| {s} | {e} | {interval(d['effect_sign'])} | {interval(d['contrast_sign'])} |"
            )
    cross = result["bi_variate_minus_bow_graph"]
    lines += [
        "",
        "NaiveOLS on `bi_variate` minus NaiveOLS on `bow_graph`: "
        f"{interval(cross['effect_sign'])} on the effect sign, "
        f"{interval(cross['contrast_sign'])} on the contrast sign.",
        "",
        "## Effect RMSE minus that of a zero effect, over all episodes",
        "",
        "| Structure | Zero effect | NaiveOLS | do-SVAR | Router |",
        "|---|---|---|---|---|",
    ]
    for s, r in result["structures"].items():
        d = r["effect_rmse_vs_zero_effect"]
        lines.append(
            f"| {s} | {d[REFERENCE]['b']:.3f} | "
            + " | ".join(interval(d[e]) for e in (REFERENCE, "do-SVAR", "GraphRouter"))
            + " |"
        )
    c = result["structures"]["pooled"]["constant_forecast"]
    lines += [
        "",
        "## Why a constant forecast exceeds one half on the effect sign",
        "",
        f"Over the {c['n_scored']} scored episodes the deviation of the factual level from the "
        f"pre-onset mean and the effect correlate at {c['correlation']:+.3f}. The pre-onset mean "
        f"predicts the sign of the effect in {c['mean_forecast_accuracy']:.3f} of them.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """Run the gates, analyse the predictions and write the record."""
    data = load(STUDY / "ident_v1_2_predictions.parquet")
    study = json.loads((STUDY / "ident_v1_2.json").read_text())
    compared = check_against_study(data, study)
    print(f"gate: {compared} stored scores and interval ends reproduced")
    result = {
        "source": "../detection_power_2026-10/ident_v1_2_predictions.parquet",
        "exploratory": True,
        "bootstrap": {"seed": BOOT_SEED, "n_boot": N_BOOT, "unit": "scored episode, paired"},
        "stored_values_reproduced": compared,
        **analyse(data),
    }
    (OUT / "contrast_sign.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    (OUT / "contrast_sign.md").write_text(render(result))
    print((OUT / "contrast_sign.md").read_text())


if __name__ == "__main__":
    main()

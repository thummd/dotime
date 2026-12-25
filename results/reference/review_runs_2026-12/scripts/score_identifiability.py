#!/usr/bin/env python
"""Runs A, B and C, scores on dot-Identifiability-v1 1.2.0.

Reads the predictions of ``predict_foundation.py`` and ``predict_adjustment.py``
and the public predictions of the detection-power study, and writes the paired
comparisons that ``REGISTRATION.md`` names (A1 to A4, B1, C1, C2) and the
exploratory ones.

Gates, asserted before a score is written: the published TabPFN and Chronos-2
rows, the stored predictions of ``FrontDoorOLS`` and ``LaggedBackDoorOLS``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from common import (
    BOOT_SEED,
    N_BOOT,
    OUT,
    RECORDS,
    STUDY,
    Cells,
    attach,
    cell_metrics,
    compare,
    interval,
    load,
    pool,
    provenance,
    sign_correct,
    write_json,
)

TABPFN = "TabPFN 2.6"
CHRONOS = "Chronos-2"
BLIND = " without the value"
BACK_DOOR = ("back_door", "observed_confounder", "confounder_mediator")
FRONT_DOOR = ("front_door", "mediator")
# The five structures on which the packaged TabPFN evaluator adjusts. On the
# other four it returns the pre-onset mean.
COVERED = (*BACK_DOOR, *FRONT_DOOR)
NULL = ("observed_confounder", "unobserved_confounder")
KEPT = (
    "n_episodes",
    "effect_n_valid",
    "effect_sign_acc",
    "contrast_sign_acc",
    "effect_rmse",
    "effect_call_rate",
    "level_rmse",
)


def published_rows(data: dict[str, Cells], order: dict[str, np.ndarray]) -> dict[str, Any]:
    """Compare the new predictions with the published TabPFN and Chronos-2 rows.

    Args:
        data: Cells with the new estimators attached.
        order: Suite order of the episode ids of each structure.

    Returns:
        Published and reproduced accuracy, count and level RMSE per row.

    Raises:
        AssertionError: If an accuracy differs or an RMSE moves by more than
            0.001.
    """
    out: dict[str, Any] = {}
    for model, file, keys, per_structure in (
        (TABPFN, "tabpfn_ident_v1_2_ps150.json", ("TabPFN_int", "TabPFN_obs"), 150),
        (CHRONOS, "chronos_ident_v1_2_full.json", ("Chronos_int", "Chronos_obs"), None),
    ):
        published = json.loads((RECORDS / "v1_2" / file).read_text())
        for name, key in zip((model, model + BLIND), keys, strict=True):
            parts = []
            for s, cells in data.items():
                c = cells[name]
                keep = np.isin(c["scm_id"], order[s][:per_structure])
                parts.append({k: v[keep] for k, v in c.items()})
            joined = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            valid, ok = sign_correct(joined["pred"], joined["y_true"], joined["y_obs"])
            row = {
                "n_scored": int(valid.sum()),
                "accuracy": float(ok[valid].mean()),
                "level_rmse": float(
                    np.sqrt(np.mean((joined["pred"] - joined["y_true"]).astype(np.float64) ** 2))
                ),
                "published_n_scored": int(published[key]["dir_n_valid_effect"]),
                "published_accuracy": float(published[key]["dir_acc_effect"]),
                "published_level_rmse": float(published[key]["pooled_rmse"]),
            }
            out[name] = row
            print(f"gate {name}: {row}")
            assert row["n_scored"] == row["published_n_scored"], name
            assert abs(row["accuracy"] - row["published_accuracy"]) < 1e-6, name
            assert abs(row["level_rmse"] - row["published_level_rmse"]) < 1e-3, name
    return out


def stored_estimators(adjustment: pd.DataFrame) -> int:
    """Check that the two published estimators of runs B and C are reproduced.

    Args:
        adjustment: Predictions of ``predict_adjustment.py``.

    Returns:
        Number of predictions compared.

    Raises:
        AssertionError: If a stored prediction differs by more than 1e-6.
    """
    n = 0
    for name, folder in (
        ("FrontDoorOLS", "detection_power_2026-10"),
        ("LaggedBackDoorOLS", "lagged_backdoor_2026-10"),
    ):
        stored = pd.read_parquet(RECORDS / folder / "ident_v1_2_predictions.parquet")
        ours = adjustment[adjustment["estimator"] == name]
        both = ours.merge(
            stored[stored["estimator"] == name], on=["scm_id"], suffixes=("", "_stored")
        )
        assert len(both) == len(ours), name
        for column in ("pred", "pred_ref"):
            gap = np.abs(both[column] - both[f"{column}_stored"]).max()
            assert gap <= 1e-6, (name, column, gap)
            n += len(both)
    return n


def summary(cells: Cells, names: tuple[str, ...]) -> dict[str, Any]:
    """The scores of some estimators on one set of episodes.

    Args:
        cells: ``{estimator: columns}``.
        names: Estimators to score.

    Returns:
        Scores by estimator.
    """
    out = {}
    for e in names:
        c = cells[e]
        m = cell_metrics(c["pred"], c["pred_ref"], c["y_true"], c["y_obs"])
        out[e] = {k: m[k] for k in KEPT}
    return out


def foundation(data: dict[str, Cells]) -> dict[str, Any]:
    """Run A: both models against their arm without the value and against regressions.

    Args:
        data: Cells with TabPFN, Chronos-2 and their blind arms attached.

    Returns:
        Per model: scores and paired comparisons, pooled over its structures
        and by structure.
    """
    # The linear regression that uses the same columns as the TabPFN evaluator.
    for s in COVERED:
        same = "BackDoorOLS" if s in BACK_DOOR else "FrontDoorOLS"
        data[s]["LinearAdjustment"] = data[s][same]
    out: dict[str, Any] = {}
    for model, structures, rivals in (
        (TABPFN, COVERED, ("NaiveOLS", "LinearAdjustment")),
        (CHRONOS, tuple(data), ("NaiveOLS",)),
    ):
        names = (model, model + BLIND, *rivals, "Mean", "Zero")
        entry: dict[str, Any] = {"structures": list(structures)}
        groups = {"pooled": pool(data, structures, names), **{s: data[s] for s in structures}}
        for g, cells in groups.items():
            entry[g] = {
                "scores": summary(cells, names),
                "comparisons": {
                    rival: compare(cells, model, rival)
                    for rival in (model + BLIND, *rivals, "Zero")
                },
            }
        null = tuple(s for s in NULL if s in structures)
        entry["null_structures"] = {
            "structures": list(null),
            "comparisons": {
                rival: compare(pool(data, null, (model, rival)), model, rival) for rival in rivals
            },
        }
        out[model] = entry
    return out


def adjustment_runs(data: dict[str, Cells], frame: pd.DataFrame) -> dict[str, Any]:
    """Runs B and C: the paired comparisons of the two new estimators.

    Args:
        data: Cells with both new estimators attached where they apply.
        frame: Predictions of ``predict_adjustment.py`` with the activations.

    Returns:
        ``B`` and ``C`` with scores and comparisons by structure.
    """
    out: dict[str, Any] = {"B": {}, "C": {}}
    for s in ("front_door", "confounder_mediator"):
        names = ("FrontDoorOLS-M1", "FrontDoorOLS", "NaiveOLS")
        out["B"][s] = {
            "scores": summary(data[s], names),
            "comparisons": {r: compare(data[s], names[0], r) for r in names[1:]},
        }
    for s in BACK_DOOR:
        names = ("NonlinearBackDoor", "LaggedBackDoorOLS", "BackDoorOLS", "NaiveOLS", "Zero")
        picked = frame[(frame["estimator"] == names[0]) & (frame["structure"] == s)]
        out["C"][s] = {
            "scores": summary(data[s], names),
            "comparisons": {r: compare(data[s], names[0], r) for r in names[1:]},
            "activations": picked["activation"].value_counts().sort_index().to_dict(),
        }
        at_state = "NonlinearBackDoor-state"
        out["C"][s]["scores"].update(summary(data[s], (at_state,)))
        out["C"][s]["exploratory_state_minus_average"] = compare(data[s], at_state, names[0])
    return out


def render(result: dict[str, Any]) -> str:
    """Markdown tables of the three runs.

    Args:
        result: The record.

    Returns:
        The text of ``identifiability.md``.
    """
    lines = [
        "# Runs A, B and C on dot-Identifiability-v1 1.2.0",
        "",
        "Written by `scripts/score_identifiability.py`. Paired bootstrap over episodes, "
        f"{N_BOOT} resamples, seed {BOOT_SEED}. Differences of accuracies and rates are in "
        "percentage points.",
    ]

    def table(title: str, groups: dict[str, Any]) -> None:
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Group | Estimator | Scored | Effect sign | Contrast sign | Effect RMSE | "
                "Predicted effect of at least 0.1 |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for g, r in groups.items():
            for e, m in r["scores"].items():
                sign = [
                    "n/a" if m[k] is None else f"{m[k]:.3f}"
                    for k in ("effect_sign_acc", "contrast_sign_acc")
                ]
                lines.append(
                    f"| {g} | {e} | {m['effect_n_valid']} | {sign[0]} | {sign[1]} | "
                    f"{m['effect_rmse']:.3f} | {m['effect_call_rate']:.3f} |"
                )
        lines.extend(
            [
                "",
                "| Group | Difference to | Effect sign | Contrast sign | Effect RMSE | "
                "Predicted effect of at least 0.1 |",
                "|---|---|---|---|---|---|",
            ]
        )
        for g, r in groups.items():
            for rival, c in r["comparisons"].items():
                signs = [
                    interval(c[k], points=True) if k in c else "n/a"
                    for k in ("effect_sign", "contrast_sign")
                ]
                lines.append(
                    f"| {g} | {rival} | {signs[0]} | {signs[1]} | {interval(c['effect_rmse'])} | "
                    f"{interval(c['effect_calls'], points=True)} |"
                )

    for model, entry in result["A"].items():
        groups = {g: r for g, r in entry.items() if isinstance(r, dict) and "scores" in r}
        table(f"Run A: {model}", groups)
    table("Run B: FrontDoorOLS with the mediator of the previous step", result["B"])
    table("Run C: nonlinear back-door regression", result["C"])
    return "\n".join([*lines, ""])


def main() -> None:
    """Attach the predictions, run the gates, score, and write the record."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", type=Path, default=OUT)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    data = load(STUDY / "ident_v1_2_predictions.parquet")
    # The scm_id is the row of the suite, so ascending ids are the suite order.
    order = {s: np.sort(cells["NaiveOLS"]["scm_id"]) for s, cells in data.items()}
    for model, stem in ((TABPFN, "tabpfn"), (CHRONOS, "chronos")):
        attach(
            data,
            args.predictions / f"ident_v1_2_{stem}.parquet",
            {model: ("pred", "pred_ref"), model + BLIND: ("pred_blind", "pred_blind")},
        )
    frame = pd.read_parquet(args.predictions / "ident_v1_2_adjustment.parquet")
    for name, rows in frame.groupby("estimator", sort=False):
        for s, g in rows.groupby("structure", sort=False):
            base = data[str(s)]["NaiveOLS"]
            g = g.sort_values("scm_id")
            assert np.array_equal(base["scm_id"], g["scm_id"].to_numpy()), (name, s)
            data[str(s)][str(name)] = {
                "scm_id": base["scm_id"],
                "pred": g["pred"].to_numpy(dtype=np.float32),
                "pred_ref": g["pred_ref"].to_numpy(dtype=np.float32),
                "y_true": base["y_true"],
                "y_obs": base["y_obs"],
            }
    gates = {
        "published_rows": published_rows(data, order),
        "stored_predictions_reproduced": stored_estimators(frame),
    }
    result = {
        "suite": "dot-Identifiability-v1",
        "suite_version": "1.2.0",
        "bootstrap": {"seed": BOOT_SEED, "n_boot": N_BOOT, "unit": "episode, paired"},
        "gates": gates,
        "A": foundation(data),
        **adjustment_runs(data, frame),
        "versions": provenance("pandas"),
    }
    write_json(args.out / "identifiability.json", result)
    (args.out / "identifiability.md").write_text(render(result))


if __name__ == "__main__":
    main()

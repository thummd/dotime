#!/usr/bin/env python
"""Exploratory tables from the stored predictions, computed after the runs.

``REGISTRATION.md`` names none of these numbers. They answer two questions that
the results of runs A and C raise:

- Run C leaves most false effects in place although its regression can take the
  true functional form. Do they follow the length of the history, as the
  sampling error of a regression does?
- Run A scores the sign of the effect. What does the sign of the level, the
  metric of the first release, show for the same predictions?

Gate: the published level-sign rows of Chronos-2 are reproduced.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from common import (
    FALSE_EFFECT_THRESHOLD,
    OUT,
    RECORDS,
    STUDY,
    Cells,
    attach,
    load,
    pool,
    provenance,
    write_json,
)

from dotime.benchmarks import load_benchmark
from dotime.reference._scoring import direction_scores

CONTROL = "observed_confounder"
REGRESSIONS = ("NaiveOLS", "BackDoorOLS", "LaggedBackDoorOLS", "NonlinearBackDoor")
# Upper ends of the history bins, in steps before the onset. The onset lies between 10 and 189.
HISTORY_BINS = (30, 60, 100, 150, 189)
COVERED = ("back_door", "observed_confounder", "confounder_mediator", "front_door", "mediator")
MODELS = {"TabPFN 2.6": ("tabpfn", COVERED), "Chronos-2": ("chronos", None)}


def treatment_histories() -> pd.DataFrame:
    """Length and spread of the treatment before the onset, for every episode of the suite.

    Returns:
        One row per episode, indexed by ``scm_id``, with ``structure``,
        ``history`` in steps, ``distance`` of the intervention value from the
        pre-onset mean in pre-onset standard deviations, and ``outside``, true
        where the value lies outside the pre-onset range.
    """
    rows = []
    for episode in load_benchmark("dot-Identifiability-v1", version="1.2.0"):
        onset = min(episode.intervention.times)
        before = episode.x_obs[:onset, episode.intervention.targets[0]].double().numpy()
        value = float(episode.intervention.values)
        rows.append(
            {
                "scm_id": episode.scm_id,
                "structure": episode.structure,
                "history": onset,
                "distance": abs(value - before.mean()) / before.std(),
                "outside": not before.min() <= value <= before.max(),
            }
        )
    frame = pd.DataFrame(rows).set_index("scm_id")
    assert len(frame) == 12150
    assert np.isfinite(frame["distance"]).all()
    print(f"[histories] n={len(frame)} steps {frame['history'].min()} to {frame['history'].max()}")
    return frame


def false_effects(cells: Cells, histories: pd.DataFrame) -> dict[str, Any]:
    """Rate of false effects on the null control by the length of the history.

    Args:
        cells: Estimators of ``observed_confounder``.
        histories: Table of :func:`treatment_histories`.

    Returns:
        Per bin: range of the history, episodes and the rate of each regression.

    Raises:
        AssertionError: If the control holds a non-zero effect.
    """
    base = cells[REGRESSIONS[0]]
    assert np.array_equal(base["y_true"], base["y_obs"]), "the control must have no effect"
    steps = histories.loc[base["scm_id"], "history"].to_numpy()
    out = []
    low = int(steps.min())
    for high in HISTORY_BINS:
        inside = (steps >= low) & (steps <= high)
        rates = {}
        for e in REGRESSIONS:
            contrast = np.abs(cells[e]["pred"] - cells[e]["pred_ref"])[inside]
            rates[e] = float((contrast >= FALSE_EFFECT_THRESHOLD).mean())
        out.append({"history": [low, high], "n_episodes": int(inside.sum()), "rate": rates})
        low = high + 1
    assert sum(b["n_episodes"] for b in out) == len(steps)
    return {"structure": CONTROL, "threshold": FALSE_EFFECT_THRESHOLD, "bins": out}


def level_signs(data: dict[str, Cells]) -> dict[str, Any]:
    """Accuracy on the sign of the level with and without the intervention value.

    Args:
        data: Cells with both models attached as ``<model>`` and ``<model> blind``.

    Returns:
        Per model: scored episodes, both accuracies and their difference.

    Raises:
        AssertionError: If Chronos-2 misses its published rows.
    """
    out = {}
    for model, (_, structures) in MODELS.items():
        cells = pool(data, structures or tuple(data), (model, f"{model} blind"))
        rows = [
            direction_scores(c["pred"], c["y_true"], c["y_obs"], "level") for c in cells.values()
        ]
        with_value, without = (float(r["dir_acc_level"]) for r in rows)
        out[model] = {
            "n_scored": rows[0]["dir_n_valid_level"],
            "with_value": with_value,
            "without_value": without,
            "difference": with_value - without,
        }
    published = json.loads((RECORDS / "v1_2" / "chronos_ident_v1_2_full.json").read_text())
    for key, row in (("Chronos_int", "with_value"), ("Chronos_obs", "without_value")):
        assert abs(out["Chronos-2"][row] - published[key]["dir_acc_level"]) < 1e-6, key
    return out


def main() -> None:
    """Load the stored predictions, compute the tables and write the record."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    data = load(STUDY / "ident_v1_2_predictions.parquet")
    for model, (stem, _) in MODELS.items():
        attach(
            data,
            OUT / f"ident_v1_2_{stem}.parquet",
            {model: ("pred", "pred_ref"), f"{model} blind": ("pred_blind", "pred_blind")},
        )
    ours = pd.read_parquet(OUT / "ident_v1_2_adjustment.parquet")
    base = data[CONTROL]["NaiveOLS"]
    for name in REGRESSIONS[2:]:
        g = ours[(ours["estimator"] == name) & (ours["structure"] == CONTROL)]
        g = g.sort_values("scm_id")
        assert np.array_equal(base["scm_id"], g["scm_id"].to_numpy()), name
        data[CONTROL][name] = {**base, "pred": g["pred"], "pred_ref": g["pred_ref"]}
        for column in ("pred", "pred_ref"):
            data[CONTROL][name][column] = g[column].to_numpy(dtype=np.float32)
    histories = treatment_histories()
    write_json(
        args.out / "exploratory.json",
        {
            "suite": "dot-Identifiability-v1",
            "suite_version": "1.2.0",
            "status": "exploratory, computed after the runs",
            "false_effects_by_history": false_effects(data[CONTROL], histories),
            "intervention_value": {
                "n_episodes": len(histories),
                "median_distance_in_pre_onset_sd": float(histories["distance"].median()),
                "share_outside_pre_onset_range": float(histories["outside"].mean()),
            },
            "level_sign": level_signs(data),
            "versions": provenance("pandas"),
        },
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Where do the false effects of the regressions on the null controls come from?

Two structures of ``dot-Identifiability-v1`` 1.2.0 have no path from the treatment to the
outcome, ``observed_confounder`` and ``unobserved_confounder``. Every effect is zero there,
so a predicted effect of at least 0.1 is a false one. The detection-power study stores the
rate of such predictions per estimator. This script splits that rate in two ways.

- By the distance between the intervention value and the factual treatment of the onset
  row, in thirds of the episodes. The threshold of 0.1 is absolute, and the predicted
  effect of a regression is its slope times this distance. A given slope error therefore
  crosses the threshold sooner where the distance is large.
- By the length of the history before the onset, in the bins of the review runs
  (``../review_runs_2026-12/exploratory.json``).

It also gives the median size of the implied slope, the predicted effect divided by the
distance. The true slope is zero.

The script reads the per-episode predictions of the study and predicts nothing again. It
first reproduces the stored rate of every estimator on each structure and the stored rates
by history, and it stops without writing if one differs. The strata therefore split the
published rates and no others. The target statistics of both arms are logged and checked
first.

Exploratory: no prediction was registered for these splits, and the cuts between the thirds
come from the data. Run it from the repository root with ``PYTHONPATH=src``. It takes a few
seconds::

    python results/reference/claim_check_2026-12/scripts/false_effect_strata.py
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from claim_check import OUT, REFERENCE, STUDY, check_targets, load_module

# The functions of the records are called and not copied, so that the threshold of a false
# effect cannot drift from the one behind the published rates.
contrast_sign = load_module(REFERENCE / "contrast_sign_2026-12" / "scripts" / "contrast_sign.py")

STRUCTURES = ("observed_confounder", "unobserved_confounder")
ESTIMATORS = ("BackDoorOLS", "NaiveOLS", "do-SVAR")
BY_HISTORY = REFERENCE / "review_runs_2026-12" / "exploratory.json"
Columns = dict[str, np.ndarray]


def cell(columns: Columns, keep: np.ndarray) -> dict[str, Any]:
    """Rate of false effects of one estimator on some episodes.

    Args:
        columns: Predictions and levels of one estimator on a null-effect structure.
        keep: Boolean mask over its episodes, with at least one of them.

    Returns:
        The number of episodes, the share with a predicted effect of at least the threshold
        of the study, and the share whose prediction does not move with the treatment value.
    """
    metrics = contrast_sign.cell_metrics(
        *(columns[c][keep] for c in ("pred", "pred_ref", "y_true", "y_obs"))
    )
    return {
        "n_episodes": int(keep.sum()),
        "rate": metrics["effect_call_rate"],
        "share_without_contrast": metrics["v_invariant_frac"],
    }


def episode_columns(structure: str, scm_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Read the distance of the intervention and the length of the history of a structure.

    Args:
        structure: Name of the structure.
        scm_id: Episode ids in the order of the prediction columns.

    Returns:
        The absolute difference between the intervention value and the factual treatment of
        the onset row, and the number of steps before the onset, both in that order.

    Raises:
        AssertionError: If the file does not hold these episodes in this order.
    """
    frame = pd.read_parquet(STUDY / "ident_v1_2_predictions.parquet")
    frame = frame[(frame["structure"] == structure) & (frame["estimator"] == ESTIMATORS[0])]
    frame = frame.sort_values("scm_id", kind="stable")
    assert np.array_equal(frame["scm_id"].to_numpy(), scm_id), structure
    values = frame[["do_value", "ref_do_value"]].to_numpy(dtype=np.float64)
    return np.abs(values[:, 0] - values[:, 1]), frame["onset"].to_numpy(dtype=np.int64)


def split(structure: str, cells: dict[str, Columns], study: dict[str, Any]) -> dict[str, Any]:
    """Split the false effects of one structure by distance and by history.

    Args:
        structure: Name of a null-effect structure.
        cells: Its prediction columns by estimator.
        study: The record of the detection-power study.

    Returns:
        The number of episodes, the target statistics, the median and the two cuts of the
        distance, the history bins, and per estimator the pooled rate, the median size of
        the implied slope and the rates by third, by bin and by both.

    Raises:
        AssertionError: If the structure holds an effect, if a distance is zero, or if a
            pooled rate is not the stored one.
    """
    base = cells[ESTIMATORS[0]]
    assert np.array_equal(base["y_true"], base["y_obs"]), "a null control must have no effect"
    distance, history = episode_columns(structure, base["scm_id"])
    assert distance.min() > 0
    cuts = np.quantile(distance, [1 / 3, 2 / 3])
    thirds = [distance <= cuts[0], (distance > cuts[0]) & (distance <= cuts[1]), distance > cuts[1]]
    stored_bins = json.loads(BY_HISTORY.read_text())["false_effects_by_history"]["bins"]
    bins = [tuple(b["history"]) for b in stored_bins]
    in_bin = [(history >= low) & (history <= high) for low, high in bins]
    assert sum(int(mask.sum()) for mask in in_bin) == history.size
    everything = np.ones(history.size, dtype=bool)
    out: dict[str, Any] = {
        "n_episodes": int(history.size),
        "targets": check_targets(structure, base["y_obs"], base["y_true"]),
        "distance": {
            "median": float(np.median(distance)),
            "cuts_between_thirds": [float(c) for c in cuts],
        },
        "history_bins": [list(b) for b in bins],
        "estimators": {},
    }
    for name in ESTIMATORS:
        stored = study["estimators"][name]["per_structure"][structure]
        if stored["false_effect_label"] != "estimated":
            # The estimator does not read the treatment value on this structure, so its
            # rate of zero says nothing about a regression.
            continue
        columns = cells[name]
        pooled = cell(columns, everything)
        assert pooled["rate"] == stored["effect_call_rate"], (structure, name)
        slope = (columns["pred"].astype(np.float64) - columns["pred_ref"]) / distance
        out["estimators"][name] = {
            **pooled,
            "median_abs_slope": float(np.median(np.abs(slope))),
            "by_distance_third": [cell(columns, third) for third in thirds],
            "by_history": [cell(columns, mask) for mask in in_bin],
            "by_history_and_distance_third": [
                [cell(columns, mask & third) for third in thirds] for mask in in_bin
            ],
        }
    return out


def reproduce_by_history(result: dict[str, Any]) -> int:
    """Assert that the rates by history are those that the review runs store.

    Args:
        result: Output of :func:`split` for the structure of the stored table.

    Returns:
        The number of stored values that were compared.

    Raises:
        AssertionError: If a number of episodes or a rate differs.
    """
    stored = json.loads(BY_HISTORY.read_text())["false_effects_by_history"]
    n = 0
    for name, ours in result["estimators"].items():
        for ours_bin, stored_bin in zip(ours["by_history"], stored["bins"], strict=True):
            if name in stored_bin["rate"]:
                assert ours_bin["n_episodes"] == stored_bin["n_episodes"], name
                assert ours_bin["rate"] == stored_bin["rate"][name], name
                n += 2
    return n


def main() -> None:
    """Split both structures and write ``false_effect_strata.json``.

    Raises:
        AssertionError: If a stored value is not reproduced or a target arm is degenerate.
    """
    data = contrast_sign.load(STUDY / "ident_v1_2_predictions.parquet")
    study = json.loads((STUDY / "ident_v1_2.json").read_text())
    structures = {s: split(s, data[s], study) for s in STRUCTURES}
    by_history = json.loads(BY_HISTORY.read_text())["false_effects_by_history"]
    reproduced = sum(len(s["estimators"]) for s in structures.values())
    reproduced += reproduce_by_history(structures[by_history["structure"]])
    out = {
        "exploratory": True,
        "source": "../detection_power_2026-10/ident_v1_2_predictions.parquet",
        "false_effect": study["protocol"]["false_effect"],
        "distance_definition": "|v - a_ref|, the intervention value against the factual treatment of the onset row",
        "structures": structures,
        "stored_values_reproduced": reproduced,
    }
    (OUT / "false_effect_strata.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    for structure, result in structures.items():
        d = result["distance"]
        print(f"{structure}: median distance {d['median']:.2f}, cuts {d['cuts_between_thirds']}")
        for name, e in result["estimators"].items():
            thirds = " / ".join(f"{100 * c['rate']:.1f}" for c in e["by_distance_third"])
            bins = " / ".join(f"{100 * c['rate']:.1f}" for c in e["by_history"])
            print(
                f"  {name:12s} {100 * e['rate']:.1f}% | thirds {thirds} | history {bins} "
                f"| median slope {e['median_abs_slope']:.3f}"
            )
    print("stored values reproduced:", reproduced)


if __name__ == "__main__":
    main()

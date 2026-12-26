#!/usr/bin/env python
"""Two controls for the transfer probes: what a trivial forecast already reaches.

Wind tunnel. The model reads the 50 rows before an impulse and predicts the 19
rows after it. The control forecasts the mean of the same 50 rows for each of
the 19 queries. It uses neither the impulse nor the setpoint.

Warfarin. The score is the correlation of the predicted curve with the measured
profile of a subject. The control is minus the time, a falling straight line. It
uses neither the dose nor any measurement.

Both controls run on the episodes of the published result files next to this
folder. The script stops if the raw data do not reproduce their true means, their
baseline error or their numbers of measurements, so a different download cannot
change a result unnoticed.

The raw data are public and not part of this repository. The wind-tunnel file is
``load_out_0.5_osr_downwind_4.csv`` of the Causal Chambers dataset
``wt_intake_impulse_v1``. The warfarin file is the table ``warfarin`` of the R
package ``nlmixr2data`` as a CSV file.

Run from the repository root::

    python results/reference/transfer/scripts/input_controls.py \
        --chamber-csv <file> --warfarin-csv <file>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
SEEDS = (0, 1, 2, 3, 4)
HISTORY_ROWS = 50  # the observation window of the evaluation script of the companion work


def load_records(kind: str) -> list[dict[str, Any]]:
    """Load the published result files of the five checkpoints with linear mechanisms.

    Args:
        kind: ``chamber`` or ``warfarin``.

    Returns:
        One record per training seed.
    """
    suffix = "_rpm_in" if kind == "chamber" else ""
    names = [f"{kind}_p13b_pnc000_linear_seed{seed}{suffix}.json" for seed in SEEDS]
    return [json.loads((HERE / name).read_text()) for name in names]


def chamber_control(csv: Path) -> dict[str, Any]:
    """Compare the model with the mean of its input rows on the wind-tunnel episodes.

    Args:
        csv: The raw wind-tunnel file.

    Returns:
        Errors, lifts over the last value and level errors of the control and
        the model, and how closely the predicted level follows the control.

    Raises:
        ValueError: If the file does not reproduce the published true means or
            the published baseline error.
    """
    speed = pd.read_csv(csv, usecols=["rpm_in"])["rpm_in"].to_numpy(float)
    records = load_records("chamber")
    episodes = records[0]["per_episode"]
    impulse = np.array([e["changepoint"] for e in episodes])
    n_queries = episodes[0]["n_queries"]
    true_mean = np.array([e["mean_gt"] for e in episodes])
    truth = np.stack([speed[i + 1 : i + 1 + n_queries] for i in impulse])
    history = np.array([speed[i - HISTORY_ROWS : i].mean() for i in impulse])

    def rmse(level: np.ndarray) -> float:
        """Pooled error of one constant forecast per episode.

        Args:
            level: One forecast per episode.

        Returns:
            Root mean squared error over all queries.
        """
        return float(np.sqrt(np.mean((truth - level[:, None]) ** 2)))

    baseline = rmse(speed[impulse - 1])
    published = records[0]["aggregate"]["naive_pooled_rmse"]
    if np.abs(truth.mean(1) - true_mean).max() > 0.01 or abs(baseline - published) > 0.01:
        raise ValueError("the wind-tunnel file does not reproduce the published episodes")
    model_rmse = [r["aggregate"]["pooled_rmse"] for r in records]
    level = np.array([[e["mean_pred"] for e in r["per_episode"]] for r in records])
    return {
        "episodes": len(episodes),
        "queries": int(truth.size),
        "history_rows": HISTORY_ROWS,
        "last_value_rmse": baseline,
        "history_mean": {
            "rmse": rmse(history),
            "lift": 1 - rmse(history) / baseline,
            "level_error": float(history.mean() / true_mean.mean() - 1),
        },
        "model": {
            "rmse_mean": float(np.mean(model_rmse)),
            "lift_mean": 1 - float(np.mean(model_rmse)) / baseline,
            "level_error": float(level.mean() / true_mean.mean() - 1),
        },
        # A correlation near one with an almost constant offset shows that the
        # predicted level is the mean of the input rows and nothing else.
        "model_level_against_history_mean": [
            {
                "seed": seed,
                "correlation": float(np.corrcoef(row, history)[0, 1]),
                "offset_mean": float((row - history).mean()),
                "offset_sd": float((row - history).std()),
            }
            for seed, row in zip(SEEDS, level, strict=True)
        ],
    }


def warfarin_control(csv: Path) -> dict[str, Any]:
    """Correlate a falling straight line with the measured concentration profiles.

    Args:
        csv: The warfarin table.

    Returns:
        Mean correlation, its smallest value and the number of subjects with a
        positive one, for the control, and the mean per seed for the model.

    Raises:
        ValueError: If the table does not hold the measurements of the published
            result files.
    """
    table = pd.read_csv(csv)
    rows = table[(table["evid"] == 0) & (table["dvid"].astype(str) == "cp")]
    # Replicated measurements are averaged first, as in the published evaluation.
    profile = rows.groupby(["id", "time"], as_index=False)["dv"].mean()
    records = load_records("warfarin")
    published = {s["subject_id"]: s["n_cp"] for s in records[0]["per_subject"]}
    if profile.groupby("id").size().to_dict() != published:
        raise ValueError("the warfarin table does not hold the published measurements")
    line = np.array([np.corrcoef(-g["time"], g["dv"])[0, 1] for _, g in profile.groupby("id")])
    return {
        "subjects": len(line),
        "measurements": len(profile),
        "falling_line": {
            "pearson_mean": float(line.mean()),
            "pearson_min": float(line.min()),
            "positive": int((line > 0).sum()),
        },
        "model_pearson_mean": [
            float(np.mean([s["pearson_r_cp"] for s in r["per_subject"]])) for r in records
        ],
    }


def main() -> None:
    """Run both controls and write ``input_controls.json``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chamber-csv", type=Path, required=True)
    parser.add_argument("--warfarin-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "input_controls.json")
    args = parser.parse_args()
    record = {
        "chamber": chamber_control(args.chamber_csv),
        "warfarin": warfarin_control(args.warfarin_csv),
    }
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()

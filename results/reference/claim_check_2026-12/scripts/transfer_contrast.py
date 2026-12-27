#!/usr/bin/env python
"""How large is the contrast of the transfer model on the queries that are scored?

Run D of ``review_runs_2026-12`` stores, for every query of ``dot-Continuous-v1`` and of the
model's own prior, what each of the five checkpoints predicts at the intervention value and
at the factual treatment value. The difference of the two predictions is the contrast. The
record of that run gives its median size over all queries, next to the median effect over
the scored queries only. The two medians therefore describe different sets of queries.

This script puts both on the same set, once for all queries and once for the scored ones,
which have an absolute effect of at least 0.1. It predicts nothing again: it reads the
stored predictions and stops without writing if it cannot reproduce the two medians of the
run record. The target statistics of both arms are logged and checked first. Run it from
the repository root. It takes a few seconds::

    python results/reference/claim_check_2026-12/scripts/transfer_contrast.py
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from claim_check import OUT, REFERENCE, check_targets

RUN = REFERENCE / "review_runs_2026-12"
# The package scores the effect sign only where the absolute effect reaches this size.
EFFECT_EPS = 0.1
N_SEEDS = 5


def contrast_by_seed(frame: pd.DataFrame, stored: dict[str, Any]) -> dict[str, Any]:
    """Summarise the contrast of every checkpoint on all queries and on the scored ones.

    Args:
        frame: The stored rows of one data set of run D, with the two levels, the two
            treatment values and both predictions of every checkpoint.
        stored: The entry of the same data set in the record of run D.

    Returns:
        The number of queries, the medians of the absolute effect, the median shift of the
        treatment on the scored queries, and one entry per checkpoint with the size of its
        contrast.

    Raises:
        AssertionError: If the counts or the two medians of the run record are not
            reproduced from the stored predictions.
    """
    effect = (frame["y_true"] - frame["y_obs"]).to_numpy()
    scored = np.abs(effect) >= EFFECT_EPS
    y_obs = frame["y_obs"].to_numpy()
    out: dict[str, Any] = {
        "n_queries": int(effect.size),
        "n_scored": int(scored.sum()),
        "median_abs_effect": float(np.median(np.abs(effect))),
        # More than half of the unscored queries have no effect at all, which is why the
        # median over all queries says nothing about the size of an effect.
        "n_effect_exactly_zero": int(np.sum(effect == 0.0)),
        "median_abs_effect_of_scored": float(np.median(np.abs(effect[scored]))),
        "median_abs_shift_of_treatment_of_scored": float(
            np.median(np.abs(frame["value"] - frame["reference"]).to_numpy()[scored])
        ),
        "per_seed": [],
    }
    assert out["n_queries"] == stored["n_queries"], (out["n_queries"], stored["n_queries"])
    assert out["n_scored"] == stored["n_scored"], (out["n_scored"], stored["n_scored"])
    gap = abs(out["median_abs_effect_of_scored"] - stored["median_abs_effect_of_scored"])
    for k in range(N_SEEDS):
        # Run D subtracts in single precision, so the same cast reproduces its median to
        # the last digit. A difference in double precision would differ in the seventh.
        at_value = frame[f"pred_{k}"].to_numpy().astype(np.float32)
        at_factual = frame[f"pred_ref_{k}"].to_numpy().astype(np.float32)
        size = np.abs((at_value - at_factual).astype(np.float64))
        entry = {
            "median_abs_contrast": float(np.median(size)),
            "median_abs_contrast_of_scored": float(np.median(size[scored])),
            "max_abs_contrast_of_scored": float(size[scored].max()),
            # The effect sign compares a prediction with the factual level. This counts the
            # scored queries on which the two predictions fall on different sides of it.
            "n_scored_with_other_effect_sign": int(
                np.sum(np.sign(at_value - y_obs)[scored] != np.sign(at_factual - y_obs)[scored])
            ),
        }
        gap = max(
            gap, abs(entry["median_abs_contrast"] - stored["per_seed"][k]["median_abs_contrast"])
        )
        out["per_seed"].append(entry)
    assert gap < 1e-12, gap
    out["largest_difference_to_run_record"] = gap
    return out


def main() -> None:
    """Check both arms, reproduce the medians of run D and write the record.

    Raises:
        AssertionError: If an arm is degenerate, or if a stored median is not reproduced.
    """
    rows = pd.read_parquet(RUN / "transfer_synthetic.parquet")
    record = json.loads((RUN / "transfer_synthetic.json").read_text())["data"]
    out: dict[str, Any] = {
        "exploratory": True,
        "source": "review_runs_2026-12/transfer_synthetic.parquet",
        "effect_eps": EFFECT_EPS,
        "data": {},
    }
    for name, stored in record.items():
        frame = rows[rows["data"] == name]
        targets = check_targets(name, frame["y_obs"].to_numpy(), frame["y_true"].to_numpy())
        out["data"][name] = {"targets": targets, **contrast_by_seed(frame, stored)}
    (OUT / "transfer_contrast.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    for name, entry in out["data"].items():
        scored = [seed["median_abs_contrast_of_scored"] for seed in entry["per_seed"]]
        every = [seed["median_abs_contrast"] for seed in entry["per_seed"]]
        print(
            f"{name}: {entry['n_scored']} of {entry['n_queries']} queries scored, median "
            f"contrast {min(scored):.4f} to {max(scored):.4f} on them and {min(every):.4f} to "
            f"{max(every):.4f} on all, median effect {entry['median_abs_effect_of_scored']:.3f} "
            f"on the scored queries"
        )


if __name__ == "__main__":
    main()

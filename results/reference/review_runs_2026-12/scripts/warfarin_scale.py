#!/usr/bin/env python
"""Run E: the pharmacokinetic task without the subject's own scale.

The warfarin adapter of the companion repository converts the output of the
model to mg/L with the mean and the standard deviation of the same subject's
measurements. The error therefore uses information about the target, and so does
its baseline, the subject's own mean. The scale enters in this last step only:
the model reads the dose and the times, and the history before the dose is
empty. Replacing the scale therefore leaves every correlation unchanged.

This script takes the scale of a subject from the other 31 subjects, with the
adapter's formula (sample mean, sample standard deviation with a floor of
0.5 mg/L, both over all their concentration measurements). The baseline
predicts their mean.

The gate reproduces the published errors with the old scale. ``--gate-only``
stops there. Run with the companion repository on ``PYTHONPATH``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from dotime.data.pk_pd.warfarin import load_warfarin
from dotime.data.pk_pd.warfarin_adapter import build_warfarin_batch

OUT = Path(__file__).resolve().parent.parent
PUBLISHED = OUT.parent / "transfer"
SEEDS = (0, 1, 2, 3, 4)
STD_FLOOR = 0.5
N_BOOT, BOOT_SEED = 2000, 20261001


def normalised_predictions(model: Any, subjects: list[Any]) -> list[np.ndarray]:
    """The model's concentration curves before the conversion to mg/L.

    Args:
        model: A checkpoint.
        subjects: The warfarin subjects.

    Returns:
        One array per subject, in the order of its concentration measurements.
    """
    curves = []
    with torch.no_grad():
        for subject in subjects:
            batch = build_warfarin_batch(subject, n_max=model.temporal_encoder.n_max)
            names = batch.pop("_query_variable_name")
            # All queries of a subject share the history, so one row is encoded
            # and repeated. This is what a full forward pass computes per row.
            one = {k: v[:1] for k, v in batch.items()}
            encoded = model.encode(one).expand(len(names), -1, -1)
            mean = model.head.predict_mean(model.query(encoded, batch))
            rows = torch.tensor([n == "cp" for n in names])
            curves.append(mean[rows].double().numpy())
    return curves


def own_scale(values: np.ndarray) -> tuple[float, float]:
    """Mean and floored standard deviation, the formula of the adapter.

    Args:
        values: Concentration measurements in mg/L.

    Returns:
        Mean and standard deviation.
    """
    return float(values.mean()), max(float(values.std(ddof=1)), STD_FLOOR)


def rmse(squared: list[np.ndarray]) -> float:
    """Root mean square over the measurements of all subjects.

    Args:
        squared: Squared errors per subject.

    Returns:
        The pooled error.
    """
    return float(np.sqrt(np.concatenate(squared).mean()))


def main() -> None:
    """Run the gate, then score both scales and write the record.

    Raises:
        AssertionError: If a published error is not reproduced.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--companion", type=Path, required=True)
    ap.add_argument("--checkpoints", type=Path, required=True)
    ap.add_argument("--gate-only", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    sys.path.insert(0, str(args.companion / "scripts"))
    from ct_evaluate import _load_model

    subjects = load_warfarin()
    truth = [s.cp_values.double().numpy() for s in subjects]
    pooled = np.concatenate(truth)
    print(
        f"[targets] {len(subjects)} subjects, {pooled.size} concentrations, "
        f"nonzero={np.mean(pooled != 0):.3f} mean={pooled.mean():.3f} var={pooled.var():.3f}"
    )
    assert len(subjects) == 32
    assert pooled.size == 247

    curves: dict[int, list[np.ndarray]] = {}
    digests = []
    published = {}
    for seed in SEEDS:
        path = args.checkpoints / f"seed{seed}.pt"
        digests.append(hashlib.sha256(path.read_bytes()).hexdigest())
        curves[seed] = normalised_predictions(_load_model(path, device="cpu"), subjects)
        squared = []
        for z, y in zip(curves[seed], truth, strict=True):
            mean, std = own_scale(y)
            squared.append((z * std + mean - y) ** 2)
        stored = json.loads(
            (PUBLISHED / f"warfarin_p13b_pnc000_linear_seed{seed}.json").read_text()
        )["aggregate"]
        published[seed] = float(stored["pooled_rmse_cp"])
        naive = rmse([(own_scale(y)[0] - y) ** 2 for y in truth])
        print(
            f"gate: seed {seed}, published {published[seed]:.5f}, here {rmse(squared):.5f}",
            flush=True,
        )
        assert abs(rmse(squared) - published[seed]) < 1e-3
        assert abs(naive - float(stored["naive_pooled_rmse_cp"])) < 1e-3
    if args.gate_only:
        return

    others = [
        own_scale(np.concatenate([y for j, y in enumerate(truth) if j != i]))
        for i in range(len(truth))
    ]
    squared = {
        seed: [
            (z * std + mean - y) ** 2
            for z, y, (mean, std) in zip(curves[seed], truth, others, strict=True)
        ]
        for seed in SEEDS
    }
    baseline = [(mean - y) ** 2 for y, (mean, _) in zip(truth, others, strict=True)]
    per_seed = [rmse(squared[s]) for s in SEEDS]
    index = np.random.default_rng(BOOT_SEED).integers(0, len(truth), size=(N_BOOT, len(truth)))
    boot = [
        float(np.mean([rmse([squared[s][i] for i in row]) for s in SEEDS]))
        - rmse([baseline[i] for i in row])
        for row in index
    ]
    record = {
        "task": "warfarin plasma concentration, 32 subjects, 247 measurements",
        "checkpoints_sha256": digests,
        "own_scale": {
            "rmse_per_seed": [published[s] for s in SEEDS],
            "rmse_mean": float(np.mean([published[s] for s in SEEDS])),
            "rmse_sd": float(np.std([published[s] for s in SEEDS], ddof=1)),
            "baseline_rmse": rmse([(own_scale(y)[0] - y) ** 2 for y in truth]),
        },
        "scale_of_the_other_subjects": {
            "rmse_per_seed": per_seed,
            "rmse_mean": float(np.mean(per_seed)),
            "rmse_sd": float(np.std(per_seed, ddof=1)),
            "baseline_rmse": rmse(baseline),
            "scale_range": {
                "mean": [min(m for m, _ in others), max(m for m, _ in others)],
                "std": [min(s for _, s in others), max(s for _, s in others)],
            },
        },
        "E1_model_minus_baseline": {
            "diff": float(np.mean(per_seed)) - rmse(baseline),
            "ci95": [float(q) for q in np.quantile(boot, [0.025, 0.975])],
            "bootstrap": f"{N_BOOT} resamples of the 32 subjects, seed {BOOT_SEED}",
        },
        "versions": {"torch": torch.__version__, "numpy": np.__version__},
    }
    (args.out / "warfarin_scale.json").write_text(json.dumps(record, indent=1) + "\n")
    print("wrote warfarin_scale.json")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Run D: does the transfer model respond to the intervention value on synthetic data?

The two transfer tasks of the paper use the checkpoints of the companion
repository ``continuous-time-causal-pfn``. Both tasks can be solved without
reading the intervention value. This run scores the same five checkpoints where
the effect is known: on ``dot-Continuous-v1``, without the queries on the
treated variable, and on fresh samples of the prior the model was trained on.

Every query is predicted twice, at the intervention value and at the mean
factual value of the treatment over the intervened rows up to the query. The
second prediction is what the model says when nothing is changed.

The companion repository and this one both call their package ``dotime``, so the
stages run in separate processes:

- ``export`` (this package) writes the suite as arrays, with the pre-onset mean
  and ``NaiveOLS`` as references.
- ``own-prior`` (companion package) samples the training prior.
- ``gate`` (companion package) replays the evaluation data of the trainer and
  compares the error of each checkpoint with the value stored in it. It also
  checks that the conversion of ``export`` gives the inputs of the companion's
  own loader.
- ``predict`` (companion package) runs the checkpoints on both data sets.
- ``score`` (this package) writes the record.
"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

SUITE, VERSION = "dot-Continuous-v1", "1.0.0"
SEEDS = (0, 1, 2, 3, 4)
N_MAX = 16
# The training prior is sampled in chunks with a seed each, so the result does
# not depend on the number of worker processes.
OWN_PRIOR_SEED = 20261225
OWN_PRIOR_CHUNKS, OWN_PRIOR_CHUNK_SIZE = 120, 100
# The settings of scripts/launch_multiseed_realdata.sh and
# configs/continuous_default.yaml in the companion repository.
TRAINING_PRIOR: dict[str, Any] = {
    "n_max": N_MAX,
    "t_range": (60, 120),
    "schedule": "regular",
    "dt": 1.0,
    "jitter": 0.3,
    "exp_rate": 1.0,
    "pair_mode": "counterfactual",
    "intervention_value_scale": 2.0,
    "intervention_window_frac": (0.1, 0.3),
    "theta_range": (0.5, 1.0),
    "sigma_range": (0.2, 0.6),
    "weight_scale": 0.5,
    "num_substeps": 2,
    "p_no_context": 0.0,
}
RANDOM_GRAPH: dict[str, Any] = {"n_max_prior": 8, "edge_prob": 0.3, "hidden_prob": 0.3}
EVAL_EVERY, EVAL_BATCHES, EVAL_BATCH_SIZE = 500, 20, 32


def window_end(treatment: np.ndarray, onset: int, value: float) -> int:
    """Last intervened row, read off the clamped treatment column.

    The released episode lists the onset row only. Inside the window the
    treatment of the intervened arm equals the value.

    Args:
        treatment: Treatment column of the intervened arm.
        onset: First intervened row.
        value: The intervention value.

    Returns:
        The last row of the run of clamped rows that starts at the onset.

    Raises:
        ValueError: If the onset row itself does not hold the value.
    """
    same = treatment[onset:] == np.float32(value)
    if not same[0]:
        raise ValueError(f"row {onset} does not hold the intervention value {value}")
    return onset + (same.size if same.all() else int(np.argmin(same))) - 1


def convert(
    x_obs: np.ndarray, x_int: np.ndarray, onset: int, target: int, value: float, query_row: int
) -> dict[str, Any]:
    """Turn the two arms of one episode into the inputs of the model.

    Args:
        x_obs: Factual arm, hidden variables as zero columns.
        x_int: Intervened arm.
        onset: First intervened row.
        target: Treated column.
        value: The intervention value.
        query_row: Row of the query.

    Returns:
        The factual rows before the onset padded to the width of the model, the
        mask of the observed variables, the last intervened row, and the mean
        factual treatment over the intervened rows up to the query.
    """
    end = window_end(x_int[:, target], onset, value)
    history = np.zeros((x_obs.shape[0], N_MAX), dtype=np.float32)
    # Rows from the onset on stay zero, the causal mask of the training loader.
    history[:onset, : x_obs.shape[1]] = x_obs[:onset]
    mask = np.zeros(N_MAX, dtype=np.float32)
    # A hidden variable is a zero column in the file. The training loader marks
    # it as padding.
    mask[: x_obs.shape[1]] = np.any(x_obs != 0.0, axis=0)
    return {
        "history": history,
        "mask": mask,
        "window_end": end,
        "reference": float(x_obs[onset : min(query_row, end) + 1, target].mean()),
    }


def export(args: argparse.Namespace) -> None:
    """Write the suite as arrays (this package).

    Args:
        args: Command-line arguments.
    """
    from estimators import with_do_value

    from dotime import baselines
    from dotime.benchmarks import load_benchmark
    from dotime.evaluation import query_obs_levels
    from dotime.qa import target_qa

    loaded = list(load_benchmark(SUITE, version=VERSION))
    episodes = [ep for ep in loaded if not ep.is_self_query]
    target_qa(episodes, dir_target="effect")
    mean, naive = baselines.get("Mean"), baselines.get("NaiveOLS")
    rows: list[dict[str, Any]] = []
    for ep in episodes:
        onset, target = min(ep.intervention.times), int(ep.intervention.targets[0])
        value, query_row = float(ep.intervention.values), int(ep.query_time_idx.reshape(-1)[0])
        item = convert(ep.x_obs.numpy(), ep.x_int.numpy(), onset, target, value, query_row)
        at_reference = with_do_value(ep, item["reference"])
        span = float(ep.x_obs.shape[0] - 1)
        rows.append(
            {
                **item,
                "scm_id": int(ep.scm_id or 0),
                "structure": str(ep.structure),
                "onset": onset,
                "t_start": float(onset),
                "start_fraction": onset / span,
                "end_fraction": item["window_end"] / span,
                "target": target,
                "value": value,
                "query_target": int(ep.query_target.reshape(-1)[0]),
                "query_fraction": query_row / span,
                "y_true": float(ep.y_true.reshape(-1)[0]),
                "y_obs": float(query_obs_levels(ep).reshape(-1)[0]),
                "mean": float(mean.predict(ep)[0]),
                "naive": float(naive.predict(ep)[0]),
                "naive_reference": float(naive.predict(at_reference)[0]),
            }
        )
    save(args.work / "suite.npz", rows)


def save(path: Path, rows: list[dict[str, Any]]) -> None:
    """Log and assert the targets of both arms, then store the rows as arrays.

    Args:
        path: Target file.
        rows: One dictionary per query.

    Raises:
        AssertionError: If an arm is constant, mostly zero or not finite.
    """
    arrays = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    effect = arrays["y_true"] - arrays["y_obs"]
    for name, x in (("factual", arrays["y_obs"]), ("intervened", arrays["y_true"])):
        print(
            f"[targets] {name}: n={x.size} nonzero={np.mean(x != 0):.4f} "
            f"mean={x.mean():.4f} var={x.var():.4f}"
        )
        assert np.isfinite(x).all(), name
        assert np.mean(x != 0) > 0.5, name
        assert x.var() > 1e-6, name
    print(f"[targets] effect: nonzero={np.mean(effect != 0):.4f} var={effect.var():.4f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    print(f"wrote {path.name}: {len(rows)} queries")


def recording_prior(seed: int, **overrides: Any) -> Any:
    """The training prior, with the two unmasked arms of the last sample kept.

    The companion's sampler returns the factual arm with every row from the
    onset on set to zero. The factual treatment inside the window is needed
    here, so the subclass keeps the arms as they pass through the permutation.

    Args:
        seed: Seed of the prior.
        **overrides: Prior settings to change.

    Returns:
        A ``RandomContinuousExtendedPrior`` with an ``arms`` attribute.
    """
    from dotime.prior.continuous.random_sampler import RandomContinuousExtendedPrior

    class RecordingPrior(RandomContinuousExtendedPrior):  # type: ignore[misc]
        """Keeps the last two permuted trajectories, factual first."""

        arms: tuple = ()

        def _permute(self, X: Any, canonical_perm: list[int]) -> Any:
            out = super()._permute(X, canonical_perm)
            self.arms = (*self.arms[-1:], out.clone())
            return out

    settings = {**TRAINING_PRIOR, **RANDOM_GRAPH, "n_min": 3, "seed": seed, **overrides}
    return RecordingPrior(**settings)


def own_prior_chunk(chunk: int) -> list[dict[str, Any]]:
    """Sample one chunk of the training prior in a worker process.

    Args:
        chunk: Index of the chunk, added to the seed.

    Returns:
        One row per query on an untreated variable.
    """
    prior = recording_prior(OWN_PRIOR_SEED + chunk)
    longest = TRAINING_PRIOR["t_range"][1]
    rows: list[dict[str, Any]] = []
    for _ in range(OWN_PRIOR_CHUNK_SIZE):
        s = prior.generate_sample()
        target, query_target = int(s["intervention_target"]), int(s["query_target"])
        if target == query_target:
            continue
        x_obs, x_int = (arm.numpy() for arm in prior.arms)
        onset, value = int(s["int_onset_idx"]), float(s["intervention_value"])
        query_row = int(np.flatnonzero(s["times"].numpy() == np.float32(s["t_query"]))[0])
        end = window_end(x_int[:, target], onset, value)
        history = np.zeros((longest, N_MAX), dtype=np.float32)
        history[: x_obs.shape[0]] = s["X_obs"].numpy()
        rows.append(
            {
                "history": history,
                "mask": s["variable_mask"].numpy(),
                "window_end": end,
                "reference": float(x_obs[onset : min(query_row, end) + 1, target].mean()),
                "onset": onset,
                "t_start": float(s["t_int_start"]),
                "start_fraction": float(s["intervention_time_start"]),
                "end_fraction": float(s["intervention_time_end"]),
                "target": target,
                "value": value,
                "query_target": query_target,
                "query_fraction": float(s["query_time"]),
                "y_true": float(s["Y_true"]),
                "y_obs": float(s["Y_obs"]),
                "mean": float(x_obs[:onset, query_target].mean()),
            }
        )
    return rows


def own_prior(args: argparse.Namespace) -> None:
    """Sample the training prior and write the queries on untreated variables.

    Args:
        args: Command-line arguments.
    """
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        parts = pool.map(own_prior_chunk, range(OWN_PRIOR_CHUNKS))
        save(args.work / "own_prior.npz", [row for part in parts for row in part])


def batch_of(data: Any, rows: slice, device: str) -> dict[str, Any]:
    """Model inputs of some queries, normalised by the companion's own function.

    Args:
        data: Arrays written by ``export`` or ``own-prior``.
        rows: The queries.
        device: Torch device.

    Returns:
        A batch in the format of the companion's training loader.
    """
    import torch
    from dotime.data.normalization import normalize_batch

    def tensor(key: str, dtype: Any) -> Any:
        return torch.as_tensor(data[key][rows], dtype=dtype)

    history = tensor("history", torch.float32)
    n, length = history.shape[:2]
    batch = {
        "X_obs": history,
        "variable_mask": tensor("mask", torch.float32),
        "times": torch.arange(length, dtype=torch.float32).expand(n, length).clone(),
        "int_onset_idx": tensor("onset", torch.long),
        "t_int_start": tensor("t_start", torch.float32),
        "intervention_target": tensor("target", torch.long),
        "intervention_type": torch.zeros(n, dtype=torch.long),
        "intervention_value": tensor("value", torch.float32),
        "intervention_time_start": tensor("start_fraction", torch.float32),
        "intervention_time_end": tensor("end_fraction", torch.float32),
        "query_target": tensor("query_target", torch.long),
        "query_time": tensor("query_fraction", torch.float32),
        "Y_true": tensor("y_true", torch.float32),
    }
    batch = normalize_batch(batch)
    return {k: v.to(device) for k, v in batch.items()}


def load_checkpoint(args: argparse.Namespace, seed: int) -> tuple[Any, dict[str, Any]]:
    """Load one public checkpoint with the companion's own loader.

    Args:
        args: Command-line arguments.
        seed: Training seed.

    Returns:
        The model, and the step, stored error and SHA-256 of the file.
    """
    import torch

    sys.path.insert(0, str(args.companion / "scripts"))
    from ct_evaluate import _load_model

    path = args.checkpoints / f"seed{seed}.pt"
    stored = torch.load(path, map_location="cpu", weights_only=False)
    facts = {
        "step": int(stored["step"]),
        "eval_rmse": float(stored["eval_rmse"]),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return _load_model(path, device=args.device), facts


def gate(args: argparse.Namespace) -> None:
    """Check the model inputs and the checkpoints before any score exists.

    Args:
        args: Command-line arguments. ``seed`` picks the checkpoint.

    Raises:
        AssertionError: If the converted inputs differ from the loader's, or if
            the replayed error differs from the stored one by more than 2%.
    """
    import torch
    from dotime.data.continuous_dataloader import ContinuousTemporalInterventionDataLoader
    from dotime.data.normalization import normalize_batch

    # 1. The conversion of the suite gives what the training loader gives. The
    #    exact start of the window is not in the released files. It lies at most
    #    one step before the onset row, so the start and end may differ by a step.
    prior = recording_prior(7, t_range=(120, 120))
    natives, converted = [], []
    for _ in range(64):
        s = prior.generate_sample()
        x_obs, x_int = (arm.numpy() for arm in prior.arms)
        # The suite stores a hidden variable as a zero column.
        hidden = s["variable_mask"].numpy()[: x_obs.shape[1]] == 0.0
        x_obs, x_int = np.where(hidden, 0.0, x_obs), np.where(hidden, 0.0, x_int)
        onset, target = int(s["int_onset_idx"]), int(s["intervention_target"])
        query_row = int(np.flatnonzero(s["times"].numpy() == np.float32(s["t_query"]))[0])
        value, span = float(s["intervention_value"]), 119.0
        item = convert(x_obs, x_int, onset, target, value, query_row)
        natives.append(s)
        converted.append(
            {
                "history": item["history"],
                "mask": item["mask"],
                "onset": onset,
                "t_start": float(onset),
                "start_fraction": onset / span,
                "end_fraction": item["window_end"] / span,
                "target": target,
                "value": value,
                "query_target": int(s["query_target"]),
                "query_fraction": query_row / span,
                "y_true": float(s["Y_true"]),
            }
        )
    keys = (
        "X_obs",
        "variable_mask",
        "times",
        "int_onset_idx",
        "t_int_start",
        "intervention_target",
        "intervention_type",
        "intervention_value",
        "intervention_time_start",
        "intervention_time_end",
        "query_target",
        "query_time",
        "Y_true",
    )
    native = normalize_batch({k: torch.stack([s[k] for s in natives]) for k in keys})
    ours = batch_of(
        {k: np.array([c[k] for c in converted]) for k in converted[0]}, slice(None), "cpu"
    )
    step = {
        "t_int_start": 1.0,
        "intervention_time_start": 1 / 119,
        "intervention_time_end": 1 / 119,
    }
    for k in (*keys, "X_obs_norm", "_norm_means", "_norm_stds"):
        gap = float((native[k].double() - ours[k].double()).abs().max())
        assert gap <= step.get(k, 0.0) + 1e-5, (k, gap)
    print("gate: the converted inputs equal those of the training loader", flush=True)
    if args.inputs_only:
        return

    # 2. The checkpoint reproduces the error the trainer stored in it. The
    #    trainer evaluates every 500 steps on the next 20 batches of one stream.
    model, facts = load_checkpoint(args, args.seed)
    # The trainer reads "args.seed or default", so seed 0 ran with the default 42.
    loader = ContinuousTemporalInterventionDataLoader(
        num_steps=EVAL_BATCHES,
        batch_size=EVAL_BATCH_SIZE,
        seed=(args.seed or 42) + 10_000,
        prior_mode="random",
        n_min_prior=3,
        target_key="Y_true",
        **TRAINING_PRIOR,
        **RANDOM_GRAPH,
    )
    errors: list[float] = []
    for _ in range(facts["step"] // EVAL_EVERY):
        batches = list(loader)
    with torch.no_grad():
        for batch in batches:
            batch = {k: v.to(args.device) if hasattr(v, "to") else v for k, v in batch.items()}
            mean = model.head.predict_mean(model(batch))
            errors.append(float(torch.sqrt(((mean - batch["Y_true_norm"]) ** 2).mean())))
    replayed = float(np.mean(errors))
    print(f"gate: seed {args.seed}, stored error {facts['eval_rmse']:.6f}, replayed {replayed:.6f}")
    assert abs(replayed / facts["eval_rmse"] - 1.0) < 0.02


def predict(args: argparse.Namespace) -> None:
    """Run the five checkpoints on both data sets at both treatment values.

    Args:
        args: Command-line arguments.

    Raises:
        AssertionError: If a prediction is not finite.
    """
    import torch

    out: dict[str, Any] = {}
    for seed in SEEDS:
        model, facts = load_checkpoint(args, seed)
        out[f"sha256_{seed}"] = facts["sha256"]
        for name in args.data:
            data = dict(np.load(args.work / f"{name}.npz"))
            n = len(data["value"])
            levels = np.zeros((2, n))
            start = time.time()
            with torch.no_grad():
                for lo in range(0, n, 256):
                    rows = slice(lo, min(lo + 256, n))
                    batch = batch_of(data, rows, args.device)
                    encoded = model.encode(batch)
                    index = torch.arange(encoded.shape[0], device=args.device)
                    mean = batch["_norm_means"][index, batch["query_target"]]
                    std = batch["_norm_stds"][index, batch["query_target"]]
                    for k, key in enumerate(("value", "reference")):
                        batch["intervention_value"] = torch.as_tensor(
                            data[key][rows], dtype=torch.float32, device=args.device
                        )
                        z = model.head.predict_mean(model.query(encoded, batch))
                        levels[k, rows] = (z * std + mean).double().cpu().numpy()
            assert np.isfinite(levels).all()
            out[f"{name}_{seed}"] = levels
            print(f"seed {seed}, {name}: {n} queries in {time.time() - start:.0f}s")
    np.savez_compressed(args.work / "levels.npz", **out)


def score(args: argparse.Namespace) -> None:
    """Score both data sets with the rules of the study and write the record.

    Args:
        args: Command-line arguments.
    """
    import pandas as pd
    from common import RECORDS, _ci, difference, provenance, sign_correct, write_json

    levels = np.load(args.work / "levels.npz")
    record: dict[str, Any] = {
        "suite": SUITE,
        "suite_version": VERSION,
        "checkpoints_sha256": [str(levels[f"sha256_{s}"]) for s in SEEDS],
        "data": {},
    }
    frames = []
    for name in ("suite", "own_prior"):
        data = np.load(args.work / f"{name}.npz")
        y_true, y_obs = (data[k].astype(np.float32) for k in ("y_true", "y_obs"))
        effect = y_true - y_obs
        columns = {
            "Mean": (data["mean"], data["mean"]),
            "Zero": (np.zeros_like(y_true), np.zeros_like(y_true)),
        }
        if "naive" in data:
            columns["NaiveOLS"] = (data["naive"], data["naive_reference"])
        per_seed = [tuple(levels[f"{name}_{s}"]) for s in SEEDS]

        def judge(
            at_value: np.ndarray,
            at_reference: np.ndarray,
            y_true: np.ndarray = y_true,
            y_obs: np.ndarray = y_obs,
            effect: np.ndarray = effect,
        ) -> dict[str, np.ndarray]:
            p, r = at_value.astype(np.float32), at_reference.astype(np.float32)
            valid, ok = sign_correct(p, y_true, y_obs)
            _, ok_reference = sign_correct(r, y_true, y_obs)
            return {
                "effect_sign": ok[valid].astype(float),
                "effect_sign_at_factual_value": ok_reference[valid].astype(float),
                "contrast_sign": (np.sign(p - r) == np.sign(effect))[valid].astype(float),
                "squared_error": ((p - r) - effect).astype(np.float64) ** 2,
                "contrast": (p - r).astype(np.float64),
            }

        seeds = [judge(*pair) for pair in per_seed]
        model = {k: np.mean([s[k] for s in seeds], axis=0) for k in seeds[0] if k != "contrast"}
        others = {k: judge(*pair) for k, pair in columns.items()}
        half = np.full_like(model["contrast_sign"], 0.5)
        zero = effect.astype(np.float64) ** 2
        rng = np.random.default_rng(20261001)
        index = rng.integers(0, zero.size, size=(2000, zero.size))
        mean_rmse = np.sqrt(np.stack([s["squared_error"] for s in seeds])[:, index].mean(axis=2))
        entry: dict[str, Any] = {
            "n_queries": int(effect.size),
            "n_scored": int(model["effect_sign"].size),
            "n_zero_effect": int(np.sum(effect == 0.0)),
            "per_seed": [
                {
                    **{
                        k: float(s[k].mean())
                        for k in ("effect_sign", "effect_sign_at_factual_value", "contrast_sign")
                    },
                    "effect_rmse": float(np.sqrt(s["squared_error"].mean())),
                    "median_abs_contrast": float(np.median(np.abs(s["contrast"]))),
                }
                for s in seeds
            ],
            "references": {
                k: {
                    "effect_sign": float(o["effect_sign"].mean()),
                    "contrast_sign": float(o["contrast_sign"].mean()),
                    "effect_rmse": float(np.sqrt(o["squared_error"].mean())),
                }
                for k, o in others.items()
            },
            "D1_value_minus_factual_value": difference(
                model["effect_sign"], model["effect_sign_at_factual_value"]
            ),
            "D2_model_minus_pre_onset_mean": difference(
                model["effect_sign"], others["Mean"]["effect_sign"]
            ),
            "contrast_sign_minus_one_half": difference(model["contrast_sign"], half),
            "effect_rmse_minus_zero_effect": {
                "a": float(np.mean([np.sqrt(s["squared_error"].mean()) for s in seeds])),
                "b": float(np.sqrt(zero.mean())),
                "ci95": _ci(mean_rmse.mean(axis=0) - np.sqrt(zero[index].mean(axis=1))),
            },
            "median_abs_effect_of_scored": float(np.median(np.abs(effect)[np.abs(effect) >= 0.1])),
        }
        entry["effect_rmse_minus_zero_effect"]["diff"] = (
            entry["effect_rmse_minus_zero_effect"]["a"]
            - entry["effect_rmse_minus_zero_effect"]["b"]
        )
        if "naive" in data:
            entry["model_minus_naive_ols"] = difference(
                model["effect_sign"], others["NaiveOLS"]["effect_sign"]
            )
            oracle = pd.read_parquet(
                RECORDS / "oracle_2026-12" / "dot-Continuous-v1-1.0.0.parquet"
            ).set_index("scm_id")
            known = oracle.loc[data["scm_id"]]
            valid = np.abs(effect) >= 0.1
            entry["generating_model_effect_sign"] = float(
                np.mean(
                    (np.sign(known["oracle_effect"]) == np.sign(known["tau"])).to_numpy()[valid]
                )
            )
            entry["by_structure"] = {
                str(s): {
                    "n_scored": int(np.sum(valid & (data["structure"] == s))),
                    "effect_sign": float(
                        model["effect_sign"][data["structure"][valid] == s].mean()
                    ),
                    "effect_sign_at_factual_value": float(
                        model["effect_sign_at_factual_value"][data["structure"][valid] == s].mean()
                    ),
                }
                for s in np.unique(data["structure"])
            }
        record["data"][name] = entry
        frame = pd.DataFrame(
            {
                "data": name,
                "row": data["scm_id"] if "scm_id" in data else np.arange(effect.size),
                "y_true": y_true,
                "y_obs": y_obs,
                "value": data["value"].astype(np.float32),
                "reference": data["reference"].astype(np.float32),
                **{
                    f"{key}_{s}": levels[f"{name}_{s}"][k].astype(np.float32)
                    for s in SEEDS
                    for k, key in enumerate(("pred", "pred_ref"))
                },
            }
        )
        frames.append(frame)
    record["versions"] = provenance("pandas")
    pd.concat(frames).to_parquet(args.out / "transfer_synthetic.parquet", index=False)
    write_json(args.out / "transfer_synthetic.json", record)


def main() -> None:
    """Run one stage."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["export", "own-prior", "gate", "predict", "score"])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--companion", type=Path, help="Checkout of the companion repository.")
    ap.add_argument("--checkpoints", type=Path, help="Folder with seed0.pt to seed4.pt.")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0, help="Checkpoint of the gate stage.")
    ap.add_argument("--inputs-only", action="store_true", help="Gate stage: skip the replay.")
    ap.add_argument("--workers", type=int, default=4, help="Own-prior stage.")
    ap.add_argument("--data", nargs="+", default=["suite", "own_prior"])
    args = ap.parse_args()
    stages = {
        "export": export,
        "own-prior": own_prior,
        "gate": gate,
        "predict": predict,
        "score": score,
    }
    stages[args.stage](args)


if __name__ == "__main__":
    main()

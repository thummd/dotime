#!/usr/bin/env python
"""Run F: how much of the gap between the observation grids comes from the Euler step?

``dot-ContinuousIrregular-v1`` takes one Euler step of 1.0 per gap on the
regular grid, two sub-steps on the jittered grid and four on the Poisson grid.
The unadjusted regression scores 0.53, 0.61 and 0.65 on them. With a single
step no effect passes from one variable to the next inside a gap, so the step
size is a candidate explanation of the difference.

This script rebuilds the 9,999 episodes with steps of at most 0.1 through the
public release builder. Every episode has a seed of its own, and the model, the
grid, the intervention window, the value and the query are drawn before the
noise. A rebuilt episode therefore differs from the released one in the
integration and the noise only.

Gates: the builder reproduces the released files with the released steps, a
jittered grid without jitter is the regular grid, and the released rows of the
regression are reproduced. ``--gate-only`` stops there.
"""

from __future__ import annotations

import argparse
import copy
import math
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from common import BOOT_SEED, N_BOOT, OUT, RECORDS, ROOT, _ci, provenance, sign_correct, write_json

from dotime import baselines
from dotime._build import episode_specs, make_episode
from dotime.benchmarks import Episode, load_benchmark
from dotime.evaluation import query_obs_levels
from dotime.qa import target_qa

SUITE, VERSION = "dot-ContinuousIrregular-v1", "1.0.0"
GRIDS = ("regular", "jittered", "poisson")
ESTIMATORS = ("NaiveOLS", "BackDoorOLS", "Mean", "Zero")
# A jittered grid with zero jitter is the regular grid, and it accepts a number
# of sub-steps. The largest gaps are 1.0, 1.5 and 4.0, so no step exceeds 0.1.
FINE = [
    {"name": "regular", "kind": "jittered", "dt": 1.0, "jitter": 0.0, "num_substeps": 10},
    {"name": "jittered", "kind": "jittered", "dt": 1.0, "jitter": 0.5, "num_substeps": 15},
    {"name": "poisson", "kind": "poisson", "rate": 1.0, "max_gap": 4.0, "num_substeps": 40},
]


def make_chunk(specs: list[dict[str, Any]]) -> bytes:
    """Build some episodes in a worker process.

    Args:
        specs: Episode specifications of the release builder.

    Returns:
        The pickled episodes. Returned as tensors, each of them would hold a
        memory map in the main process, and a suite needs more of these than a
        default Linux kernel allows.
    """
    return pickle.dumps([make_episode(s) for s in specs])


def build(config: dict[str, Any], seed: int, workers: int) -> list[Episode]:
    """Build a suite with the per-episode seeds of the release builder.

    Args:
        config: The suite's entry of the release config.
        seed: The suite's seed.
        workers: Number of processes. The result does not depend on it.

    Returns:
        The episodes in suite order.
    """
    specs = episode_specs(config, seed, 1.0)
    size = math.ceil(len(specs) / (8 * workers))
    chunks = [specs[i : i + size] for i in range(0, len(specs), size)]
    with ProcessPoolExecutor(workers) as pool:
        return [ep for part in pool.map(make_chunk, chunks) for ep in pickle.loads(part)]


def largest_gap(released: list[Episode], rebuilt: list[Episode]) -> float:
    """Largest difference between two lists of episodes over all stored values.

    Args:
        released: Episodes of the released files.
        rebuilt: The same episodes from the builder.

    Returns:
        The largest absolute difference relative to one plus the magnitude.

    Raises:
        AssertionError: If an episode has another query or intervention.
    """
    worst = 0.0
    for a, b in zip(released, rebuilt, strict=True):
        assert a.scm_id == b.scm_id
        assert a.structure == b.structure
        assert a.intervention.targets == b.intervention.targets
        assert a.intervention.times == b.intervention.times
        assert torch.equal(a.query_target, b.query_target)
        assert torch.equal(a.query_time_idx, b.query_time_idx)
        for x, y in ((a.x_obs, b.x_obs), (a.x_int, b.x_int), (a.y_true, b.y_true)):
            worst = max(worst, float(((x - y).abs() / (1.0 + x.abs())).max()))
    return worst


def scored(episodes: list[Episode]) -> dict[str, Any]:
    """Per-episode correctness of the regressions, without self-queries.

    Args:
        episodes: All episodes of one build.

    Returns:
        Grid of each episode, whether it is scored, correctness by estimator,
        and the levels of both arms.
    """
    kept = [ep for ep in episodes if not ep.is_self_query]
    target_qa(kept, dir_target="effect")
    y_true = np.array([float(ep.y_true.reshape(-1)[0]) for ep in kept], dtype=np.float32)
    y_obs = np.array([float(query_obs_levels(ep).reshape(-1)[0]) for ep in kept], dtype=np.float32)
    out: dict[str, Any] = {
        "scm_id": np.array([int(ep.scm_id or 0) for ep in kept]),
        "grid": np.array([str(ep.metadata["schedule"]) for ep in kept]),
        "y_true": y_true,
        "y_obs": y_obs,
        "ok": {},
    }
    for name in ESTIMATORS:
        model = baselines.get(name)
        pred = np.array([float(model.predict(ep)[0]) for ep in kept], dtype=np.float32)
        valid, ok = sign_correct(pred, y_true, y_obs)
        out["ok"][name] = ok
        out["valid"] = valid
    return out


def rows(result: dict[str, Any]) -> dict[str, Any]:
    """Accuracy and target statistics per grid.

    Args:
        result: Output of :func:`scored`.

    Returns:
        Per grid: episodes, scored episodes, accuracy by estimator, share of
        effects of at least 0.1, and the standard deviation of the factual
        level.
    """
    out = {}
    for g in GRIDS:
        m = result["grid"] == g
        keep = m & result["valid"]
        out[g] = {
            "n_episodes": int(m.sum()),
            "n_scored": int(keep.sum()),
            "effect_sign": {e: float(ok[keep].mean()) for e, ok in result["ok"].items()},
            "share_scored": float(result["valid"][m].mean()),
            "sd_factual_level": float(result["y_obs"][m].std()),
            "max_abs_factual_level": float(np.abs(result["y_obs"][m]).max()),
        }
    return out


def gaps(before: dict[str, Any], after: dict[str, Any], name: str) -> dict[str, Any]:
    """Difference to the regular grid before and after the change of the step.

    The two builds hold the same models and queries, so a resample draws the
    same episodes in both.

    Args:
        before: Released steps, output of :func:`scored`.
        after: Fine steps, the same episodes.
        name: Estimator.

    Returns:
        Per irregular grid: the gap in accuracy for both step sizes, the change
        of the gap, and 95% intervals.
    """
    assert np.array_equal(before["scm_id"], after["scm_id"])
    rng = np.random.default_rng(BOOT_SEED)
    draws: dict[str, dict[str, np.ndarray]] = {}
    point: dict[str, dict[str, float]] = {}
    for g in GRIDS:
        members = np.flatnonzero(before["grid"] == g)
        index = members[rng.integers(0, members.size, size=(N_BOOT, members.size))]
        draws[g], point[g] = {}, {}
        for step, r in (("released", before), ("fine", after)):
            hit = (r["ok"][name] & r["valid"]).astype(float)
            valid = r["valid"].astype(float)
            draws[g][step] = hit[index].sum(axis=1) / valid[index].sum(axis=1)
            point[g][step] = float(hit[members].sum() / valid[members].sum())
    out = {}
    for g in GRIDS[1:]:
        d = {s: draws[g][s] - draws["regular"][s] for s in ("released", "fine")}
        p = {s: point[g][s] - point["regular"][s] for s in ("released", "fine")}
        out[g] = {
            **{s: {"diff": p[s], "ci95": _ci(d[s])} for s in p},
            "change": {"diff": p["fine"] - p["released"], "ci95": _ci(d["fine"] - d["released"])},
        }
    out["regular_fine_minus_released"] = {
        "diff": point["regular"]["fine"] - point["regular"]["released"],
        "ci95": _ci(draws["regular"]["fine"] - draws["regular"]["released"]),
    }
    return out


def main() -> None:
    """Run the gates, rebuild the suite with fine steps, score and write.

    Raises:
        AssertionError: If a gate fails.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gate-only", action="store_true")
    ap.add_argument(
        "--gate-episodes", type=int, help="Rebuild only the first episodes in the gate."
    )
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    config = yaml.safe_load(
        (ROOT / "scripts" / "release_config_continuous_irregular.yaml").read_text()
    )["suites"][SUITE]
    seed = int(config["seed"])
    released = list(load_benchmark(SUITE, version=VERSION))

    start = time.time()
    if args.gate_episodes:
        specs = episode_specs(config, seed, 1.0)[: args.gate_episodes]
        again = [make_episode(s) for s in specs]
    else:
        again = build(config, seed, args.workers)
    worst = largest_gap(released[: len(again)], again)
    print(f"gate: {len(again)} episodes rebuilt, largest difference {worst:.2e}", flush=True)
    assert worst < 1e-3
    plain = copy.deepcopy(config)
    plain["schedules"] = [{**FINE[0], "num_substeps": 1}, *config["schedules"][1:]]
    specs = [s for s in episode_specs(plain, seed, 1.0)[:90] if s["idx"] % 3 == 0]
    worst_regular = largest_gap(
        [released[s["idx"]] for s in specs], [make_episode(s) for s in specs]
    )
    print(f"gate: zero jitter is the regular grid, largest difference {worst_regular:.2e}")
    assert worst_regular < 1e-3
    if args.gate_only:
        return

    before = scored(released)
    table = rows(before)
    stored = RECORDS / "audit_2026-11" / "continuous_irregular_per_schedule_noself.json"
    published = yaml.safe_load(stored.read_text())["groups"]
    for g in GRIDS:
        for e in ESTIMATORS:
            want = published[g]["baselines"][e]
            assert table[g]["n_scored"] == want["dir_n_valid"], (g, e)
            assert abs(table[g]["effect_sign"][e] - want["dir_acc"]) < 1e-6, (g, e)
    print("gate: the published rows are reproduced", flush=True)

    fine = copy.deepcopy(config)
    fine["schedules"] = FINE
    rebuilt = build(fine, seed, args.workers)
    print(f"{len(rebuilt)} episodes with fine steps after {time.time() - start:.0f}s", flush=True)
    # The rebuilt episodes must keep the systems: same queries, same values.
    for a, b in zip(released, rebuilt, strict=True):
        assert a.intervention.times == b.intervention.times
        assert a.intervention.values == b.intervention.values
        assert torch.equal(a.query_target, b.query_target)
        assert torch.equal(a.query_time_idx, b.query_time_idx)
    after = scored(rebuilt)
    record = {
        "suite": SUITE,
        "suite_version": VERSION,
        "fine_schedules": FINE,
        "largest_fine_step": 0.1,
        "gates": {
            "released_rebuild_largest_difference": worst,
            "zero_jitter_largest_difference": worst_regular,
        },
        "released_steps": table,
        "fine_steps": rows(after),
        "gap_to_regular": {e: gaps(before, after, e) for e in ("NaiveOLS", "BackDoorOLS")},
        "bootstrap": {"seed": BOOT_SEED, "n_boot": N_BOOT, "unit": "episode within grid, paired"},
        "versions": provenance("pyyaml"),
    }
    write_json(args.out / "step_size.json", record)


if __name__ == "__main__":
    main()

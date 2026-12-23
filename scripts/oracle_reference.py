"""Estimate the oracle paired effect of every episode of a frozen suite version.

For each episode the script rebuilds the generating model with
:func:`dotime.oracle.rebuild_episode` and checks the rebuilt episode against the
md5-verified cached release row: both arms, the query and the target, bit for
bit. It checks the continuation against the latent arms with
:func:`dotime.oracle.replay_error`, then estimates the oracle's implied effect
with :func:`dotime.oracle.oracle_effect`. A release mismatch or a replay gap
above ``--replay-tol`` stops the run before anything is written.

    python scripts/oracle_reference.py --suite dot-Identifiability-v1 --version 1.2.0
    python scripts/oracle_reference.py --suite dot-Continuous-v1 --version 1.0.0 --workers 12
    python scripts/oracle_reference.py --suite dot-Identifiability-v1 --version 1.2.0 --per-structure 20

It writes ``<out>/<suite>-<version>.parquet`` with one row per episode and
``<out>/<suite>-<version>.json`` with provenance and a summary. ``<out>``
defaults to ``output/oracle``, which git ignores. The cached suites are read
from ``$DOTIME_CACHE`` or ``~/.cache/dotime``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml

import dotime
from dotime import _release_io
from dotime._build import episode_seed, episode_specs
from dotime.benchmarks import _SUITE_REGISTRY
from dotime.oracle import oracle_effect, rebuild_episode, replay_error

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _ROOT / "scripts"
# Suite versions whose arms share one noise realisation, with their release config.
SUPPORTED = {
    ("dot-Identifiability-v1", "1.1.0"): "release_config_v1_1.yaml",
    ("dot-Identifiability-v1", "1.2.0"): "release_config_v1_2.yaml",
    ("dot-Continuous-v1", "1.0.0"): "release_config.yaml",
}
STRATA = ((0.0, 1.0, "<1"), (1.0, 3.0, "1-3"), (3.0, math.inf, ">3"))


def load_suite(cache: Path, name: str, version: str) -> dict:
    """Load the specs and the md5-verified release rows of one suite version.

    Args:
        cache: The DoTime cache root.
        name: Suite name, for example ``dot-Identifiability-v1``.
        version: Suite version, for example ``1.2.0``.

    Returns:
        A dict with the config file and its sha256, the suite seed, the
        manifest, the specs indexed like the release, and the released
        episodes as the frozen-suite loader reads them.

    Raises:
        SystemExit: If the version is not supported, the cache is missing, a
            shard fails its md5, or config, manifest and seed derivation
            disagree.
    """
    config = SUPPORTED.get((name, version))
    if config is None:
        raise SystemExit(f"{name} {version} is not supported, choose from {sorted(SUPPORTED)}")
    cfg_all = yaml.safe_load((_SCRIPTS / config).read_text())
    cfg = cfg_all["suites"][name]
    derived = int(cfg_all["seed"]) + 1000 * (list(cfg_all["suites"]).index(name) + 1)
    suite_dir = cache / f"{name}-{version}"
    if not (suite_dir / "manifest.json").exists():
        raise SystemExit(f"no cached copy of {name} {version} under {cache}")
    manifest = json.loads((suite_dir / "manifest.json").read_text())
    if (
        cfg["version"] != version
        or manifest["version"] != version
        or int(manifest["seed"]) != derived
    ):
        raise SystemExit(
            f"{name} {version}: config {cfg['version']}, manifest {manifest['version']},"
            f" manifest seed {manifest['seed']} against derived {derived}"
        )
    for shard in manifest["shards"]:
        path = suite_dir / shard["file"]
        if _release_io._md5(path) != shard["md5"]:
            raise SystemExit(f"{path} fails its md5")
    # The loader's own reader resolves each query row from the suite's
    # declared query-time encoding, so the script reads rows as users do.
    released = list(_release_io.read_suite(_SUITE_REGISTRY[name].for_version(version), suite_dir))
    specs = episode_specs(cfg, int(manifest["seed"]), 1.0)
    if len(specs) != len(released) or len(specs) != int(manifest["n_episodes"]):
        raise SystemExit(
            f"{len(specs)} specs, {len(released)} rows, {manifest['n_episodes']} in the manifest"
        )
    return {
        "config": config,
        "config_sha256": hashlib.sha256((_SCRIPTS / config).read_bytes()).hexdigest(),
        "suite_seed": int(manifest["seed"]),
        "manifest": manifest,
        "specs": specs,
        "released": released,
    }


def release_rows(released: list) -> list[dict]:
    """Reduce the released episodes to one small, picklable dict per episode.

    Args:
        released: Episodes as :func:`dotime._release_io.read_suite` returns them.

    Returns:
        Per-row dicts with ``scm_id``, ``structure``, both arms as float32
        arrays of shape ``(T, N)``, ``query_target``, ``query_row``, ``y_true``
        and the intervention's target, onset and value.

    Raises:
        ValueError: If an episode has more than one query.
    """
    rows = []
    for ep in released:
        if ep.query_target.numel() != 1:
            raise ValueError(f"episode {ep.scm_id} has {ep.query_target.numel()} queries")
        rows.append(
            {
                "scm_id": int(ep.scm_id),
                "structure": ep.structure,
                "x_obs": ep.x_obs.numpy().astype(np.float32),
                "x_int": ep.x_int.numpy().astype(np.float32),
                "query_target": int(ep.query_target[0]),
                "query_row": int(ep.query_time_idx[0]),
                "y_true": np.float32(ep.y_true[0]),
                "target": int(ep.intervention.targets[0]),
                "onset": int(ep.intervention.times[0]),
                "value": float(ep.intervention.values),
            }
        )
    return rows


def log_target_stats(label: str, rows: list[dict]) -> None:
    """Log and assert the target statistics per arm before any estimate.

    Args:
        label: Name of the suite version.
        rows: Release rows from :func:`release_rows`.

    Returns:
        None.

    Raises:
        SystemExit: If a target is not finite or an arm has no variance.
    """
    y_int = np.array([r["y_true"] for r in rows], dtype=np.float64)
    y_obs = np.array(
        [r["x_obs"][r["query_row"], r["query_target"]] for r in rows], dtype=np.float64
    )
    tau = y_int - y_obs
    for name, arm in (("y_obs", y_obs), ("y_int", y_int)):
        print(
            f"[{label}] {name}: nonzero {np.mean(arm != 0):.3f} mean {arm.mean():+.4f} var {arm.var():.4f}",
            flush=True,
        )
        if not np.all(np.isfinite(arm)) or arm.var() <= 0:
            raise SystemExit(f"{label}: {name} is not finite or has no variance")
    print(
        f"[{label}] effect: nonzero {np.mean(tau != 0):.3f} mean {tau.mean():+.4f} var {tau.var():.4f}",
        flush=True,
    )


def _init_worker() -> None:
    """Give each worker one thread, as the release builder does.

    Returns:
        None.

    Raises:
        RuntimeError: If torch refuses the thread setting.
    """
    torch.set_num_threads(1)


def estimate_one(task: tuple) -> dict:
    """Rebuild one episode, check it against its release row and estimate its oracle.

    Args:
        task: ``(spec, row, draws, mc_seed)``.

    Returns:
        One result row. ``release_equal`` is False if any released array
        differs from the rebuilt one.

    Raises:
        ValueError: If the rebuild fails its own checks.
    """
    spec, row, draws, mc_seed = task
    reb = rebuild_episode(spec)
    ep = reb.episode
    release_equal = (
        np.array_equal(ep.x_obs.numpy(), row["x_obs"])
        and np.array_equal(ep.x_int.numpy(), row["x_int"])
        and int(ep.query_target[0]) == row["query_target"]
        and reb.query_row == row["query_row"]
        and np.float32(ep.y_true[0]) == row["y_true"]
        and ep.scm_id == row["scm_id"]
    )
    est = oracle_effect(
        reb, draws, torch.Generator().manual_seed(episode_seed(mc_seed, spec["idx"]))
    )
    pre = row["x_obs"][: row["onset"], row["target"]].astype(np.float64)
    sd = pre.std(ddof=1) if pre.size > 1 else 0.0
    q_canon = int(ep.query_target[0])
    return {
        "scm_id": ep.scm_id,
        "structure": ep.structure,
        "kind": reb.kind,
        "onset": reb.onset,
        "query_row": reb.query_row,
        "query_target": q_canon,
        "self_query": q_canon == row["target"],
        "query_in_window": bool(ep.metadata.get("query_in_window", reb.query_row == reb.onset)),
        "dose": (row["value"] - pre.mean()) / sd if sd > 0 else float("nan"),
        "y_obs": float(ep.x_obs[reb.query_row, q_canon]),
        "y_int": float(ep.y_true[0]),
        "tau": reb.realized_effect,
        "oracle_effect": est.effect,
        "oracle_std": est.std,
        "oracle_se": est.se,
        "n_draws": est.n_draws,
        "n_dropped": est.n_dropped,
        "replay_error": replay_error(reb),
        "release_equal": bool(release_equal),
    }


def _rmse(x: np.ndarray) -> float:
    """Root mean square of an array, NaN when empty.

    Args:
        x: Values.

    Returns:
        The root mean square.

    Raises:
        TypeError: If ``x`` is not numeric.
    """
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else float("nan")


def _cell(tau: np.ndarray, oracle: np.ndarray) -> dict:
    """Summarise one cell: anchor and oracle error on its non-null episodes.

    Args:
        tau: Realised effects of the cell.
        oracle: Oracle effects of the same episodes.

    Returns:
        Counts, anchor RMSE, oracle RMSE, their ratio (nRMSE) and the mean
        absolute oracle effect on the null episodes.

    Raises:
        ValueError: If the arrays differ in length.
    """
    if tau.shape != oracle.shape:
        raise ValueError("tau and oracle must align")
    nz = tau != 0
    anchor, err = _rmse(tau[nz]), _rmse(oracle[nz] - tau[nz])
    return {
        "n": int(tau.size),
        "n_nonnull": int(nz.sum()),
        "anchor_rmse": anchor,
        "oracle_rmse": err,
        "oracle_nrmse": err / anchor if nz.any() and anchor > 0 else float("nan"),
        "null_mean_abs_oracle": float(np.mean(np.abs(oracle[~nz])))
        if (~nz).any()
        else float("nan"),
    }


def summarise(results: list[dict]) -> dict:
    """Summarise the oracle per structure (and regime) and per dose stratum.

    Continuous self-queries, which read the clamped treatment, are kept out of
    the structure cells and summarised on their own.

    Args:
        results: Rows from :func:`estimate_one`.

    Returns:
        The summary dict.

    Raises:
        KeyError: If a result row lacks a field.
    """
    cols = {k: np.array([r[k] for r in results]) for k in results[0]}
    keys = cols["structure"].astype(object)
    if cols["kind"][0] == "continuous":
        regime = np.where(
            cols["self_query"],
            "self",
            np.where(cols["query_in_window"], "in-window", "post-window"),
        )
        keys = np.array(
            [f"{s} {g}" for s, g in zip(cols["structure"], regime, strict=True)], dtype=object
        )
    out: dict = {"cells": {}, "dose_strata": {}}
    for key in sorted(set(keys)):
        m = keys == key
        out["cells"][key] = _cell(cols["tau"][m], cols["oracle_effect"][m])
    usable = ~np.char.endswith(keys.astype(str), " self")
    dose = np.abs(cols["dose"])
    for lo, hi, label in STRATA:
        m = usable & (dose >= lo) & (dose < hi)
        out["dose_strata"][label] = _cell(cols["tau"][m], cols["oracle_effect"][m])
    out["pooled"] = _cell(cols["tau"][usable], cols["oracle_effect"][usable])
    return out


def provenance(args: argparse.Namespace, suite: dict, elapsed: float, results: list[dict]) -> dict:
    """Record what produced the estimates.

    Args:
        args: The parsed command line.
        suite: The loaded suite from :func:`load_suite`.
        elapsed: Wall time in seconds.
        results: The result rows.

    Returns:
        The provenance dict.

    Raises:
        OSError: If git cannot be run.
    """

    def git(*cmd: str) -> str:
        return subprocess.run(
            ["git", "-C", str(_ROOT), *cmd], capture_output=True, text=True, check=True
        ).stdout.strip()

    return {
        "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "git_head": git("rev-parse", "HEAD"),
        # Untracked files count here: new code that is not committed would
        # otherwise leave git_head naming a commit without it.
        "git_dirty": bool(
            git("status", "--porcelain", "--untracked-files=all", "--", "src", "scripts")
        ),
        "dotime_version": dotime.__version__,
        "dotime_path": str(Path(dotime.__file__).parent),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "suite": args.suite,
        "version": args.version,
        "config": suite["config"],
        "config_sha256": suite["config_sha256"],
        "manifest_config_hash": suite["manifest"].get("config_hash"),
        "suite_seed": suite["suite_seed"],
        "draws": args.draws,
        "mc_seed": args.mc_seed,
        "replay_tol": args.replay_tol,
        "episodes": len(results),
        "max_replay_error": max(r["replay_error"] for r in results),
        "dropped_draws": int(sum(r["n_dropped"] for r in results)),
        "seconds": round(elapsed, 1),
        "oracle": "expected paired effect at the query given the full latent state before the onset, hidden variables included",
    }


def main() -> int:
    """Run the oracle over one suite version and write the parquet and JSON files.

    Returns:
        Process exit code, zero on success.

    Raises:
        SystemExit: If a release check or a replay check fails.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--draws", type=int, default=256)
    parser.add_argument("--mc-seed", type=int, default=20261223)
    parser.add_argument("--replay-tol", type=float, default=1e-6)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument(
        "--per-structure", type=int, default=0, help="first N episodes per structure, 0 for all"
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(os.environ.get("DOTIME_CACHE", Path.home() / ".cache" / "dotime")),
    )
    parser.add_argument("--out", type=Path, default=_ROOT / "output" / "oracle")
    args = parser.parse_args()

    label = f"{args.suite}-{args.version}"
    suite = load_suite(args.cache, args.suite, args.version)
    rows = release_rows(suite["released"])
    log_target_stats(label, rows)
    tasks, taken = [], {}
    for spec, row in zip(suite["specs"], rows, strict=True):
        if args.per_structure and taken.get(row["structure"], 0) >= args.per_structure:
            continue
        taken[row["structure"]] = taken.get(row["structure"], 0) + 1
        tasks.append((spec, row, args.draws, args.mc_seed))
    print(
        f"[{label}] {len(tasks)} episodes, {args.draws} draws each, {args.workers} workers",
        flush=True,
    )
    start = time.time()
    with ProcessPoolExecutor(
        args.workers, mp_context=get_context("spawn"), initializer=_init_worker
    ) as ex:
        results = list(ex.map(estimate_one, tasks, chunksize=16))
    elapsed = time.time() - start
    mismatched = [r["scm_id"] for r in results if not r["release_equal"]]
    replay_bad = [r["scm_id"] for r in results if r["replay_error"] > args.replay_tol]
    if mismatched or replay_bad:
        raise SystemExit(
            f"{label}: release mismatches {mismatched[:10]}, replay gaps {replay_bad[:10]}"
        )
    summary = {"provenance": provenance(args, suite, elapsed, results), **summarise(results)}
    args.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(results), args.out / f"{label}.parquet")
    (args.out / f"{label}.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[{label}] {len(results)} episodes in {elapsed:.0f} s, release equal and replay within"
        f" {args.replay_tol:g}, max replay error {summary['provenance']['max_replay_error']:.2e}"
    )
    for key, cell in {
        **summary["cells"],
        **{f"dose {k}": v for k, v in summary["dose_strata"].items()},
    }.items():
        print(
            f"[{label}] {key:34s} n {cell['n']:5d} non-null {cell['n_nonnull']:5d} anchor {cell['anchor_rmse']:.3f}"
            f" oracle {cell['oracle_rmse']:.3f} nRMSE {cell['oracle_nrmse']:.3f}"
            f" null |oracle| {cell['null_mean_abs_oracle']:.4f}"
        )
    print(f"[{label}] wrote {args.out / (label + '.parquet')} and .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

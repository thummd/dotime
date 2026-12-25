#!/usr/bin/env python
"""Run A, predictions: TabPFN and Chronos-2 on every episode, at three treatment values.

The published rows score TabPFN on the first 150 episodes per structure and
keep no per-episode predictions, so neither a paired interval nor the sign of a
model's own contrast can be computed from them. This script calls the packaged
prediction functions unchanged (:func:`dotime.reference.tabpfn.predict` and
:func:`dotime.reference.chronos.predict`) and stores one row per episode:

- ``pred``: the prediction at the intervention value,
- ``pred_ref``: the prediction at the factual treatment of the onset row,
- ``pred_blind``: the packaged arm without the value. TabPFN then reads the last
  observed treatment, and Chronos-2 forecasts the outcome from its own history.

The work is split over processes with ``--shard`` and joined with ``--merge``.
``--smoke`` runs a few episodes and prints no prediction and no score.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from common import OUT, provenance, write_json
from estimators import reference_do_value, with_do_value

from dotime.benchmarks import Episode, load_benchmark
from dotime.qa import target_qa
from dotime.reference import chronos, tabpfn

SUITE = "dot-Identifiability-v1"
CHRONOS_ID = "amazon/chronos-2"


class CachedRegressor:
    """The packaged TabPFN regressor, fitted once per training set.

    The packaged functions build and fit a new regressor for every call. The
    three calls per episode share their training rows and differ in the query
    rows only. The regressor has a fixed random state, so a reused fit gives the
    prediction of a repeated one and saves two of three model loads.
    """

    factory: ClassVar[Any] = None
    fitted: ClassVar[dict[bytes, Any]] = {}

    def fit(self, x: np.ndarray, y: np.ndarray) -> CachedRegressor:
        """Fit, or reuse the fit of the same training rows.

        Args:
            x: Feature rows.
            y: Targets.

        Returns:
            The regressor itself.
        """
        key = hashlib.sha256(x.tobytes() + b"|" + y.tobytes()).digest()
        if key not in self.fitted:
            self.fitted[key] = self.factory().fit(x, y)
        self._model = self.fitted[key]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict with the fitted regressor.

        Args:
            x: Query rows.

        Returns:
            Predicted means.
        """
        return self._model.predict(x)


def predict_episode(model: str, pipeline: Any, ep: Episode) -> tuple[float, float, float]:
    """The three predictions of one episode.

    Args:
        model: ``"tabpfn"`` or ``"chronos"``.
        pipeline: The Chronos pipeline, unused for TabPFN.
        ep: The episode.

    Returns:
        Predictions at the intervention value, at the factual treatment of the
        onset row, and without the value.
    """
    at_reference = with_do_value(ep, reference_do_value(ep))
    if model == "tabpfn":
        # One episode's training rows never recur in the next one.
        CachedRegressor.fitted.clear()
        return (
            tabpfn.predict(ep),
            tabpfn.predict(at_reference),
            tabpfn.predict(ep, observational=True),
        )
    return (
        chronos.predict(pipeline, ep, True),
        chronos.predict(pipeline, at_reference, True),
        chronos.predict(pipeline, ep, False),
    )


def run_shard(args: argparse.Namespace) -> None:
    """Predict one shard of the suite and write it to the work folder.

    Args:
        args: Command-line arguments.

    Raises:
        FloatingPointError: If a prediction is not finite.
    """
    episodes = list(load_benchmark(SUITE, version=args.version))
    # Step-zero check of both arms and the effect, before any model loads.
    target_qa(episodes, dir_target="effect")
    if args.limit_per_structure is not None:
        kept: dict[str, int] = {}
        chosen = []
        for ep in episodes:
            s = str(ep.structure)
            kept[s] = kept.get(s, 0) + 1
            if kept[s] <= args.limit_per_structure:
                chosen.append(ep)
        episodes = chosen
    episodes = episodes[args.shard :: args.num_shards]
    pipeline = None
    if args.model == "tabpfn":
        CachedRegressor.factory = tabpfn._regressor()
        tabpfn._regressor = lambda: CachedRegressor
    else:
        pipeline = chronos._load_pipeline(CHRONOS_ID, args.device)
    start = time.time()
    rows = []
    for i, ep in enumerate(episodes):
        rows.append(
            (int(ep.scm_id or 0), str(ep.structure), *predict_episode(args.model, pipeline, ep))
        )
        if (i + 1) % 100 == 0:
            print(f"shard {args.shard}: {i + 1}/{len(episodes)} ({time.time() - start:.0f}s)")
    frame = pd.DataFrame(rows, columns=["scm_id", "structure", "pred", "pred_ref", "pred_blind"])
    if not np.isfinite(frame[["pred", "pred_ref", "pred_blind"]].to_numpy()).all():
        raise FloatingPointError("a prediction is not finite")
    print(f"shard {args.shard}: {len(frame)} episodes, all finite, {time.time() - start:.0f}s")
    args.work.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.work / f"{args.model}_{args.shard:02d}.parquet", index=False)


def smoke(args: argparse.Namespace) -> None:
    """Check on version 1.1.0 that a cached fit gives the packaged prediction.

    Args:
        args: Command-line arguments. ``limit_per_structure`` sets the size.

    Raises:
        AssertionError: If a cached and a fresh prediction differ.
    """
    episodes = list(load_benchmark(SUITE, version="1.1.0"))
    seen: dict[str, int] = {}
    chosen = []
    for ep in episodes:
        s = str(ep.structure)
        seen[s] = seen.get(s, 0) + 1
        if seen[s] <= (args.limit_per_structure or 1):
            chosen.append(ep)
    pipeline = None
    if args.model == "chronos":
        pipeline = chronos._load_pipeline(CHRONOS_ID, args.device)
        fresh = [predict_episode("chronos", pipeline, ep) for ep in chosen]
        again = [predict_episode("chronos", pipeline, ep) for ep in chosen]
    else:
        packaged = tabpfn._regressor
        fresh = [
            (
                tabpfn.predict(ep),
                tabpfn.predict(with_do_value(ep, reference_do_value(ep))),
                tabpfn.predict(ep, observational=True),
            )
            for ep in chosen
        ]
        CachedRegressor.factory = packaged()
        tabpfn._regressor = lambda: CachedRegressor
        again = [predict_episode("tabpfn", None, ep) for ep in chosen]
    gap = float(np.abs(np.array(fresh) - np.array(again)).max())
    print(f"smoke: {len(chosen)} episodes of 1.1.0, largest difference {gap:.2e}")
    assert gap < 1e-4, gap


def merge(args: argparse.Namespace) -> None:
    """Join the shards, check that they cover the suite, and write the record.

    Args:
        args: Command-line arguments.

    Raises:
        AssertionError: If an episode is missing or predicted twice.
    """
    parts = [args.work / f"{args.model}_{k:02d}.parquet" for k in range(args.num_shards)]
    frame = pd.concat([pd.read_parquet(p) for p in parts]).sort_values("scm_id")
    ids = [int(ep.scm_id or 0) for ep in load_benchmark(SUITE, version=args.version)]
    assert frame["scm_id"].tolist() == sorted(ids), "the shards do not cover the suite once"
    # Stored in single precision, the precision in which every row is scored.
    frame = frame.astype({c: np.float32 for c in ("pred", "pred_ref", "pred_blind")})
    frame.to_parquet(OUT / f"ident_v1_2_{args.model}.parquet", index=False)
    record: dict[str, Any] = {"suite": SUITE, "suite_version": args.version, "n": len(frame)}
    if args.model == "tabpfn":
        from tabpfn.settings import settings

        record["model_version"] = str(settings.tabpfn.model_version)
        record["versions"] = provenance("tabpfn", "pandas")
    else:
        record["model_id"] = CHRONOS_ID
        record["versions"] = provenance("chronos-forecasting", "transformers", "pandas")
    write_json(OUT / f"ident_v1_2_{args.model}.json", record)


def main() -> None:
    """Parse the arguments and run one shard, the merge or the smoke test."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["tabpfn", "chronos"], required=True)
    ap.add_argument("--version", default="1.2.0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit-per-structure", type=int)
    ap.add_argument("--device", default="cuda:0", help="Chronos-2 only. TabPFN picks its own.")
    ap.add_argument("--work", type=Path, required=True, help="Folder for the shards.")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        smoke(args)
    elif args.merge:
        merge(args)
    else:
        run_shard(args)


if __name__ == "__main__":
    main()

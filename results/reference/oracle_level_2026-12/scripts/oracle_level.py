#!/usr/bin/env python
"""Effect sign of the generating model's level forecast on dot-Identifiability-v1 1.2.0.

The official effect-sign score compares ``pred(v) - y_obs`` with ``y_true - y_obs``. A
forecast made before the onset cannot know the noise in ``y_obs``, so even the generating
model misses some signs. The record ``../oracle_2026-12`` holds the expected effect of that
model but not its expected level, which the score needs. This script adds the level.

For every scored episode, one with an absolute effect of at least 0.1, it rebuilds the
generating model from the seed. It continues both arms from the full state before the onset
with fresh noise that the two arms share. The mean level at the query under the intervention
is the forecast that is scored. Two variants show how to read the score. The first repeats
the forecast with other draws. The second counts the expected effect twice, which shows that
the score of the generating model is no ceiling.

Four gates are asserted before anything is written. The shards of the suite pass their md5,
and the target statistics of both arms are logged and checked. The realised levels equal the
released ones. The expected effects equal those of ``../oracle_2026-12`` bit for bit, which
proves that the draws are the same. The scores of the reference estimators equal those of
``../contrast_sign_2026-12``.

Exploratory: no prediction was registered. Run from the repository root with
``PYTHONPATH=src``::

    python results/reference/oracle_level_2026-12/scripts/oracle_level.py --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

import dotime
from dotime import oracle
from dotime._build import episode_seed
from dotime.evaluation import DIR_ACC_EPS

OUT = Path(__file__).resolve().parents[1]
REFERENCE = OUT.parent
# The loader, the checks per arm and the bootstrap are imported and not copied, so this
# record cannot drift from the two that it extends.
sys.path[:0] = [
    str(REFERENCE.parents[1] / "scripts"),
    str(REFERENCE / "contrast_sign_2026-12/scripts"),
]
import contrast_sign  # noqa: E402
import oracle_reference  # noqa: E402

SUITE, VERSION = "dot-Identifiability-v1", "1.2.0"
MODEL, CHECK, DOUBLED = "GeneratingModel", "GeneratingModel-check", "GeneratingModel-doubled"
ESTIMATORS = ("NaiveOLS", "do-SVAR", "GraphRouter")
CHECK_DRAWS, CHECK_SEED = 1024, 20261226
LEVELS = ["expected_y_obs", "expected_y_int", "expected_y_obs_check", "expected_y_int_check"]


@torch.no_grad()
def expected_levels(task: tuple[dict, int, int]) -> dict[str, float]:
    """Rebuild one episode and average its level at the query in both arms.

    Args:
        task: ``(spec, draws, mc_seed)``, the build spec of the episode and the number and
            seed of the draws in ``../oracle_2026-12``.

    Returns:
        The id of the episode, its realised levels, the expected effect, and the expected
        level of each arm for both sets of draws.

    Raises:
        ValueError: If a draw is not finite.
    """
    spec, draws, mc_seed = task
    model = oracle.rebuild_episode(spec)
    row, query = model.query_row, model.query_topo
    out: dict[str, float] = {
        "scm_id": int(model.episode.scm_id),
        "y_obs": float(model.x_obs_latent[row, query]),
        "y_int": float(model.x_int_latent[row, query]),
    }
    for n, seed, suffix in ((draws, mc_seed, ""), (CHECK_DRAWS, CHECK_SEED, "_check")):
        generator = torch.Generator().manual_seed(episode_seed(seed, spec["idx"]))
        # oracle_effect() returns only the difference of the two arms. These are its own
        # steps, and main() compares that difference with the published one.
        arms = oracle._continue(model, oracle._fresh_noise(model, n, generator))
        factual, intervened = (arm[:, -1, query] for arm in arms)
        if not torch.isfinite(factual + intervened).all():
            raise ValueError(f"episode {out['scm_id']}: a draw is not finite")
        out[f"expected_y_obs{suffix}"] = float(factual.double().mean())
        out[f"expected_y_int{suffix}"] = float(intervened.double().mean())
        out[f"expected_effect{suffix}"] = float((intervened - factual).double().mean())
    return out


def scored_cells(cells: contrast_sign.Cells, frame: pd.DataFrame) -> contrast_sign.Cells:
    """Join the estimators of the study and the generating model on the scored episodes.

    Args:
        cells: The columns of one structure by estimator, over all its episodes.
        frame: Realised and expected levels of the scored episodes as float32, indexed by
            ``scm_id``.

    Returns:
        The columns of :data:`ESTIMATORS` and of the three forecasts of the generating
        model, on the scored episodes of the structure.

    Raises:
        AssertionError: If a realised level differs from the released one.
    """
    keep = np.isin(cells[contrast_sign.REFERENCE]["scm_id"], frame.index)
    out = {e: {c: v[keep] for c, v in cells[e].items()} for e in ESTIMATORS}
    base = out[contrast_sign.REFERENCE]
    own = {k: v.to_numpy() for k, v in frame.loc[base["scm_id"]].items()}
    assert np.array_equal(own["y_obs"], base["y_obs"])
    assert np.array_equal(own["y_int"], base["y_true"])
    obs, level, obs_check, level_check = (own[k] for k in LEVELS)
    for name, pred, ref in (
        (MODEL, level, obs),
        (CHECK, level_check, obs_check),
        (DOUBLED, 2 * level - obs, obs),
    ):
        out[name] = {**base, "pred": pred, "pred_ref": ref}
    return out


def score(cells: contrast_sign.Cells) -> dict[str, Any]:
    """Score one structure, or all of them together.

    Args:
        cells: Output of :func:`scored_cells`, or several of them concatenated.

    Returns:
        Both sign accuracies, the paired differences of the generating model to the
        estimators, and the level error on the same episodes.
    """
    out: dict[str, Any] = {"n_scored": int(cells[MODEL]["pred"].size)}
    for name in ("effect", "contrast"):
        ok = contrast_sign.correct(cells, name)
        out[f"{name}_sign"] = {e: float(v.mean()) for e, v in ok.items()}
        out[f"{name}_sign_lead"] = {
            e: contrast_sign.difference(ok[MODEL], ok[e]) for e in ESTIMATORS
        }
    out["level_rmse"] = {
        e: float(np.sqrt(np.mean((c["pred"] - c["y_true"]).astype(np.float64) ** 2)))
        for e, c in cells.items()
    }
    return out


def main() -> None:
    """Rebuild the episodes, run the gates, score the forecasts and write the record.

    Returns:
        None.

    Raises:
        AssertionError: If a gate fails.
        SystemExit: If the cached suite is missing or fails its md5.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(os.environ.get("DOTIME_CACHE", Path.home() / ".cache" / "dotime")),
    )
    args = parser.parse_args()

    label = f"{SUITE}-{VERSION}"
    settings = json.loads((REFERENCE / f"oracle_2026-12/{label}.json").read_text())["provenance"]
    suite = oracle_reference.load_suite(args.cache, SUITE, VERSION)
    oracle_reference.log_target_stats(label, oracle_reference.release_rows(suite["released"]))
    published = pd.read_parquet(REFERENCE / f"oracle_2026-12/{label}.parquet")
    published = published.set_index("scm_id").sort_index()
    published = published[published["tau"].abs() >= DIR_ACC_EPS]
    tasks = [(suite["specs"][i], settings["draws"], settings["mc_seed"]) for i in published.index]
    with ProcessPoolExecutor(
        args.workers, mp_context=get_context("spawn"), initializer=oracle_reference._init_worker
    ) as pool:
        frame = pd.DataFrame(pool.map(expected_levels, tasks, chunksize=32))
    frame = frame.set_index("scm_id")
    assert frame.index.equals(published.index)
    assert np.array_equal(frame["expected_effect"], published["oracle_effect"])

    # Scored as stored: the predictions of the study are float32 too.
    frame = frame[["y_obs", "y_int", *LEVELS]].astype(np.float32)
    data = contrast_sign.load(contrast_sign.STUDY / "ident_v1_2_predictions.parquet")
    # A null-effect control has no scored episode.
    scored = {s: scored_cells(c, frame) for s, c in data.items()}
    scored = {s: c for s, c in scored.items() if c[MODEL]["pred"].size}
    result = {s: score(c) for s, c in (*scored.items(), ("pooled", contrast_sign.pooled(scored)))}
    stored = json.loads((contrast_sign.OUT / "contrast_sign.json").read_text())["structures"]
    for s, r in result.items():
        assert r["n_scored"] == stored[s]["n_scored"], s
        for name in ("effect_sign", "contrast_sign"):
            for e in ESTIMATORS:
                assert r[name][e] == stored[s]["accuracy"][e][name], (s, e, name)

    frame[LEVELS].reset_index().to_parquet(OUT / "oracle_level.parquet", index=False)
    out = {
        "suite": SUITE,
        "version": VERSION,
        "exploratory": True,
        "forecasts": {
            MODEL: "Expected level at the query under the intervention, given the full state "
            "before the onset, hidden variables included",
            CHECK: "The same with other draws",
            DOUBLED: "The first forecast plus the expected effect, so the effect counts twice",
        },
        "draws": {
            MODEL: {"n": settings["draws"], "seed": settings["mc_seed"]},
            CHECK: {"n": CHECK_DRAWS, "seed": CHECK_SEED},
        },
        "bootstrap": {"seed": contrast_sign.BOOT_SEED, "n_boot": contrast_sign.N_BOOT},
        "environment": {
            "dotime": dotime.__version__,
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "structures": result,
    }
    (OUT / "oracle_level.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    for s, r in result.items():
        for key in ("effect_sign", "contrast_sign", "level_rmse"):
            print(f"{s:22s} {key:14s}", {e: round(v, 3) for e, v in r[key].items()})


if __name__ == "__main__":
    main()

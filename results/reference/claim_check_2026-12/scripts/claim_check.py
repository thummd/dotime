#!/usr/bin/env python
"""Recompute four statements about stored results that no record held on its own.

Every number comes from files of this repository. Nothing is simulated or trained.

1. The three registered tests of the Do-Over-Time PFN, split by whether a model saw the
   structure in training. The registered analyses store the pooled difference and the
   trained half. This script adds the untrained half with the same functions.
2. The registered prediction P5, that an unobserved confounder costs ``NaiveOLS`` accuracy.
   The script repeats its bootstrap with many more resamples, because the lower end of the
   stored interval lies next to zero.
3. The effect error of the reference estimators where ``do-SVAR`` fits its model and where
   it abstains.
4. The number of variables of the generic episodes that survive the retries at
   ``N_max = 60`` and ``K_max = 8``.

Each part first reproduces the value that is already stored and asserts that it is equal.
The target statistics of both arms are logged and checked before any score is computed.

Exploratory: no prediction was registered for this script. Run it from the repository root
with ``PYTHONPATH=src``. It takes about a minute::

    python results/reference/claim_check_2026-12/scripts/claim_check.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from dotime.evaluation import DIR_ACC_EPS
from dotime.qa import arm_stats

OUT = Path(__file__).resolve().parents[1]
REFERENCE = OUT.parent
STUDY = REFERENCE / "detection_power_2026-10"
TESTS = {
    "re-test": ("prereg_2026-09", "s13_predictions.parquet"),
    "first later test": ("prereg_2026-11", "s14_predictions.parquet"),
    "second later test": ("prereg_2026-10_s15", "s15_predictions.parquet"),
}
N_RESAMPLES = 400_000
N_SEEDS = 2_000
SEED = 20261226


def load_module(path: Path) -> ModuleType:
    """Import a script of another record by its path.

    Args:
        path: The Python file.

    Returns:
        The module.
    """
    # Two records hold a file of the same name, so a plain import would return whichever
    # folder comes first on the path.
    spec = importlib.util.spec_from_file_location(f"{path.parents[1].name}_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_targets(name: str, y_obs: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    """Log the target statistics of both arms and refuse a degenerate one.

    Args:
        name: Label of the log line.
        y_obs: Factual levels at the query.
        y_true: Levels at the query under the intervention.

    Returns:
        The statistics by arm.

    Raises:
        AssertionError: If an arm is not finite, has no variance or is mostly zero.
    """
    out = {"factual": arm_stats(y_obs), "intervened": arm_stats(y_true)}
    for arm, s in out.items():
        print(
            f"[targets] {name:18s} {arm:10s} n={s['n']} nonzero={s['nonzero_frac']:.3f} "
            f"mean={s['mean']:+.3f} var={s['var']:.3f}"
        )
        for ok in (s["n_nonfinite"] == 0, s["var"] > 0, s["nonzero_frac"] >= 0.5):
            assert ok, (name, arm)
    return out


def registered_test(folder: str, file: str) -> dict[str, Any]:
    """Split one registered test by trained and untrained structures.

    Args:
        folder: Record of the test under ``results/reference``.
        file: Its per-episode predictions.

    Returns:
        For all six scored structures and for each half, the number of episodes, the mean
        accuracy of both arms and the difference with its registered intervals.

    Raises:
        AssertionError: If the pooled or the trained difference is not the stored one.
    """
    registered = load_module(REFERENCE / folder / "scripts/analyze_prereg.py")
    stored = json.loads((REFERENCE / folder / "results.json").read_text())
    cols = registered.load_predictions(REFERENCE / folder / file)
    _, first = np.unique(cols["scm_id"], return_index=True)
    structure = cols["structure"][first]
    y_true, y_obs = cols["y_true"][first], cols["y_obs"][first]
    out: dict[str, Any] = {"targets": check_targets(folder, y_obs, y_true)}
    scored = np.isin(structure, registered.PRIMARY_STRUCTURES)
    scored &= np.abs(y_true - y_obs) >= registered.EPS
    trained = np.isin(structure, registered.TRAINING_STRUCTURES)
    for name, mask in (
        ("all", scored),
        ("trained", scored & trained),
        ("untrained", scored & ~trained),
    ):
        table = registered.arm_table(cols, mask)
        res = registered.contrast(table, "int", "B", registered.SEEDS)
        intervals = (res["seed_ci95"], res["boot_ci95"])
        out[name] = {
            "n": int(mask.sum()),
            "accuracy": {
                arm: float(np.mean([table[(arm, s)].mean() for s in registered.SEEDS]))
                for arm in ("int", "B")
            },
            "difference": res["estimate"],
            "per_seed": res["per_seed"],
            "seed_ci95": res["seed_ci95"],
            "boot_ci95": res["boot_ci95"],
            # The registered label uses the outer ends of the two intervals.
            "outer_ci95": [min(i[0] for i in intervals), max(i[1] for i in intervals)],
        }
    for name, key in (("all", "primary"), ("trained", "S1_pooled_training_structures")):
        for field, stored_field in (("difference", "estimate"), ("boot_ci95", "boot_ci95")):
            assert out[name][field] == stored[key][stored_field], (folder, name, field)
    return out


def load_study() -> pd.DataFrame:
    """Load the per-episode predictions of the reference estimators.

    Returns:
        One row per episode and estimator with the effect, the contrast of the estimator
        and whether the episode is scored.
    """
    frame = pd.read_parquet(STUDY / "ident_v1_2_predictions.parquet")
    levels = ["y_true", "y_obs", "pred", "pred_ref"]
    # The study scores the stored float32 levels, and so does this script.
    frame = frame[["structure", "scm_id", "estimator", "onset", *levels]].copy()
    frame["effect"] = frame["y_true"] - frame["y_obs"]
    frame["scored"] = frame["effect"].abs() >= DIR_ACC_EPS
    frame["contrast"] = frame["pred"].astype(np.float64) - frame["pred_ref"]
    return frame


def confounder_cost(frame: pd.DataFrame) -> dict[str, Any]:
    """Repeat the bootstrap of P5 with many resamples and with many seeds.

    Args:
        frame: Output of :func:`load_study`.

    Returns:
        The loss of ``NaiveOLS`` from ``bi_variate`` to ``bow_graph``, the stored interval,
        the interval of :data:`N_RESAMPLES` resamples, the Wald interval, and the share of
        :data:`N_SEEDS` seeds whose interval of 2,000 resamples lies above zero.

    Raises:
        AssertionError: If the loss is not the stored one.
    """
    naive = frame[(frame["estimator"] == "NaiveOLS") & frame["scored"]]
    hits = np.sign(naive["pred"] - naive["y_obs"]) == np.sign(naive["effect"])
    (k_a, n_a), (k_b, n_b) = (
        (int(hits[naive["structure"] == s].sum()), int((naive["structure"] == s).sum()))
        for s in ("bi_variate", "bow_graph")
    )
    p_a, p_b = k_a / n_a, k_b / n_b
    study = json.loads((STUDY / "ident_v1_2.json").read_text())
    stored = study["cross_structure"]["bi_variate - bow_graph"]["NaiveOLS"]
    assert np.isclose(p_a - p_b, stored["diff"], rtol=0, atol=1e-12)
    assert stored["n_valid"] == [n_a, n_b]
    rng = np.random.default_rng(SEED)

    def resampled(size: Any) -> np.ndarray:
        # The mean of n resampled hits is a binomial share, so no index has to be drawn.
        return rng.binomial(n_a, p_a, size) / n_a - rng.binomial(n_b, p_b, size) / n_b

    lower = np.percentile(resampled((N_SEEDS, 2_000)), 2.5, axis=1)
    half = 1.959964 * np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    return {
        "hits": {"bi_variate": [k_a, n_a], "bow_graph": [k_b, n_b]},
        "loss": p_a - p_b,
        "stored_ci95": stored["ci95"],
        "stored_n_boot": int(study["protocol"]["bootstrap"]["n_boot"]),
        "ci95": np.percentile(resampled(N_RESAMPLES), [2.5, 97.5]).tolist(),
        "n_boot": N_RESAMPLES,
        "wald_ci95": [p_a - p_b - half, p_a - p_b + half],
        "share_of_seeds_above_zero": float((lower > 0).mean()),
        "n_seeds": N_SEEDS,
    }


def abstentions(frame: pd.DataFrame) -> dict[str, Any]:
    """Split the effect error by whether ``do-SVAR`` fits its model.

    Args:
        frame: Output of :func:`load_study`.

    Returns:
        The number of abstentions, the onsets of both groups, and the effect RMSE of every
        estimator over all episodes, over the fitted ones and over the abstentions. The key
        ``NaiveOLS, same abstentions`` replaces the contrast of ``NaiveOLS`` by zero wherever
        ``do-SVAR`` abstains.
    """
    wide = frame.pivot(index="scm_id", columns="estimator", values="contrast")
    base = frame[frame["estimator"] == "do-SVAR"].set_index("scm_id").reindex(wide.index)
    effect = base["y_true"].astype(np.float64) - base["y_obs"]
    # do-SVAR returns the pre-onset mean when the history is too short for its regression.
    # Its contrast is then exactly zero.
    abstains = wide["do-SVAR"] == 0
    wide["NaiveOLS, same abstentions"] = wide["NaiveOLS"].where(~abstains, 0.0)
    groups = {"all": abstains | True, "fits": ~abstains, "abstains": abstains}
    return {
        "n": {name: int(mask.sum()) for name, mask in groups.items()},
        "onset": {
            name: [int(base.loc[mask, "onset"].min()), int(base.loc[mask, "onset"].max())]
            for name, mask in groups.items()
        },
        "effect_rmse": {
            name: {
                e: float(np.sqrt(np.mean((wide.loc[mask, e] - effect[mask]) ** 2)))
                for e in wide
                if wide[e].notna().all()
            }
            for name, mask in groups.items()
        },
    }


def survivor_size() -> dict[str, Any]:
    """Measure the number of variables of the generic episodes that survive the retries.

    Returns:
        The number of episodes and the median number of variables for the first attempt, for
        the last attempt, and for the episodes whose last attempt has no diverged arm. The
        key ``rule_before_0_2_0`` holds the survivors of the older retry rule.

    Raises:
        AssertionError: If a count or a median is not the stored one.
    """
    record = json.loads((REFERENCE / "audit_2026-09/half_diverged_scaling.json").read_text())
    config, retries = record["60_8"], 3

    def diverged(attempt: dict[str, Any]) -> bool:
        return attempt["obs_zero"] or attempt["int_zero"]

    def both_diverged(attempt: dict[str, Any]) -> bool:
        return attempt["obs_zero"] and attempt["int_zero"]

    # The package redraws while either arm has diverged. Before 0.2.0 it redrew only while
    # both had, and the median of the survivors depends on that rule.
    last, last_older = (
        [
            next((a for a in attempts[: retries + 1] if not redraw(a)), attempts[: retries + 1][-1])
            for attempts in config["rows"]
        ]
        for redraw in (diverged, both_diverged)
    )
    survivors, survivors_older = (
        [a["N"] for a in kept if not diverged(a)] for kept in (last, last_older)
    )
    first = [attempts[0]["N"] for attempts in config["rows"]]
    stored = config["sequences"]["either"]
    assert np.median(first) == stored["0"]["N_median"]
    assert np.median([a["N"] for a in last]) == stored[str(retries)]["N_median"]
    assert len(last) - len(survivors) == stored[str(retries)]["either_zeroed"]
    return {
        "n_max": 60,
        "k_max": 8,
        "retries": retries,
        "n_episodes": len(last),
        "n_diverged": {"first": stored["0"]["either_zeroed"], "last": len(last) - len(survivors)},
        "median_n_vars": {
            "first_attempt": float(np.median(first)),
            "last_attempt": float(np.median([a["N"] for a in last])),
            "survivors": float(np.median(survivors)),
        },
        "n_survivors": len(survivors),
        "rule_before_0_2_0": {
            "n_survivors": len(survivors_older),
            "median_n_vars": float(np.median(survivors_older)),
        },
    }


def main() -> None:
    """Run the four parts and write ``claim_check.json``.

    Raises:
        AssertionError: If a stored value is not reproduced.
    """
    frame = load_study()
    one = frame[frame["estimator"] == "NaiveOLS"]
    out = {
        "exploratory": True,
        "targets": check_targets(
            "reference study", one["y_obs"].to_numpy(), one["y_true"].to_numpy()
        ),
        "registered_tests": {
            name: registered_test(folder, file) for name, (folder, file) in TESTS.items()
        },
        "confounder_cost_naive_ols": confounder_cost(frame),
        "do_svar_abstentions": abstentions(frame),
        "generic_survivors": survivor_size(),
        "seed": SEED,
    }
    (OUT / "claim_check.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    for name, test in out["registered_tests"].items():
        for half in ("all", "trained", "untrained"):
            r = test[half]
            print(
                f"{name:18s} {half:10s} n={r['n']:5d} int {r['accuracy']['int']:.3f} "
                f"ablation {r['accuracy']['B']:.3f} difference {100 * r['difference']:+.1f} "
                f"[{100 * r['outer_ci95'][0]:+.1f}, {100 * r['outer_ci95'][1]:+.1f}] points"
            )
    for key in ("confounder_cost_naive_ols", "do_svar_abstentions", "generic_survivors"):
        print(key, json.dumps(out[key], indent=1))


if __name__ == "__main__":
    main()

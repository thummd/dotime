#!/usr/bin/env python
"""Runs B and C, predictions: a longer front-door set and a nonlinear back-door regression.

Run B. The second regression of ``FrontDoorOLS`` is ``Y_t ~ M_t + A_t + Y_{t-1}``.
It leaves ``M_t <- M_{t-1} -> Y_t`` open on ``front_door`` and
``M_t <- M_{t-1} <- A_{t-1} <- X_{t-1} -> Y_t`` open on ``confounder_mediator``
(``scripts/adjustment_set_audit.py``). ``FrontDoorOLS-M1`` adds ``M_{t-1}``, which
closes both.

Run C. Every mechanism of the suite is one activation of a linear map of its
parents, plus Gaussian noise. ``NonlinearBackDoor`` fits each of the four
activations of the suite to a linear map of ``A_t``, ``X_t``, ``A_{t-1}``,
``X_{t-1}`` and ``Y_{t-1}`` by least squares and keeps the best fit. On
``back_door`` and ``observed_confounder`` this family contains the true
mechanism of the outcome. On ``confounder_mediator`` it does not, because the
effect passes through the mediator. ``LaggedBackDoorOLS`` is the linear
regression on the same variables, with the same average over the observed rows,
so the two differ in the activation only. ``NonlinearBackDoor-state`` evaluates
the same fit at the episode's own state (the confounder of the onset row and the
previous row) and not at the average over the rows. It is exploratory.

Each estimator predicts at the intervention value and at the factual treatment
of the onset row. ``--self-test`` checks both estimators on simulated systems
with known effects and touches no released episode.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from common import OUT, provenance, write_json
from estimators import (
    FrontDoorOLS,
    PackageEstimator,
    do_value,
    onset_row,
    query_col,
    reference_do_value,
    treatment_col,
)
from scipy.optimize import least_squares

from dotime.baselines import _back_door_columns, _front_door_columns, _ols_fit
from dotime.benchmarks import Episode, load_benchmark
from dotime.qa import target_qa

SUITE, VERSION = "dot-Identifiability-v1", "1.2.0"
FRONT_DOOR = ("front_door", "confounder_mediator")
BACK_DOOR = ("back_door", "observed_confounder", "confounder_mediator")
SEED = 20261225
# A weak penalty for short histories and flat activations. It corresponds to a
# prior standard deviation of 3 for the weights at the noise level 0.3 of the
# suite, six times the spread the generator draws them with.
RIDGE = 1e-2
RANDOM_STARTS = 4

Function = Callable[[np.ndarray], np.ndarray]
ACTIVATIONS: dict[str, tuple[Function, Function]] = {
    "identity": (lambda z: z, np.ones_like),
    "tanh": (np.tanh, lambda z: 1.0 - np.tanh(z) ** 2),
    "relu": (lambda z: np.maximum(z, 0.0), lambda z: (z > 0.0).astype(z.dtype)),
    "tanh_relu": (
        lambda z: np.tanh(np.maximum(z, 0.0)),
        lambda z: np.where(z > 0.0, 1.0 - np.tanh(z) ** 2, 0.0),
    ),
}


def front_door_level(
    a: np.ndarray, m: np.ndarray, y: np.ndarray, value: float, lagged_mediator: bool
) -> float:
    """Front-door prediction of the outcome level under ``do(A = value)``.

    Args:
        a: Treatment before the onset.
        m: Mediator before the onset.
        y: Outcome before the onset.
        value: The treatment value.
        lagged_mediator: Whether the outcome regression also reads the mediator
            of the previous step. Without it this is ``FrontDoorOLS``.

    Returns:
        The predicted level.
    """
    alpha = _ols_fit(np.column_stack([a[1:], m[:-1]]), m[1:])[1]
    design = [m[1:], a[1:], y[:-1], *([m[:-1]] if lagged_mediator else [])]
    gamma = _ols_fit(np.column_stack(design), y[1:])[1]
    return float(y.mean() + alpha * gamma * (value - a.mean()))


def fit_best_activation(
    design: np.ndarray, y: np.ndarray, rng: np.random.Generator
) -> tuple[str, np.ndarray]:
    """Fit ``y ~ g(design @ theta)`` for every activation and keep the best.

    The objective is not convex, so each activation starts from the linear
    fit, from the linear fit of the outcome mapped back through the activation,
    and from normal draws with twice the spread of the generator's weight prior,
    which also reach optima far from the linear fit.

    Args:
        design: Regressors with the intercept in the first column.
        y: Outcome.
        rng: Generator of the random starts.

    Returns:
        Name of the activation with the smallest penalised residual sum of
        squares, and its coefficients.
    """
    p = design.shape[1]
    penalty = math.sqrt(RIDGE) * np.eye(p)
    padded = np.vstack([design, penalty])
    linear = np.linalg.lstsq(padded, np.concatenate([y, np.zeros(p)]), rcond=None)[0]
    inverse = np.arctanh(np.clip(y, -0.95, 0.95))
    mapped = np.linalg.lstsq(padded, np.concatenate([inverse, np.zeros(p)]), rcond=None)[0]
    scale = np.array([0.5, *([1.0] * (p - 1))])
    starts = [linear, mapped, *(rng.standard_normal((RANDOM_STARTS, p)) * scale)]
    residual = np.concatenate([design @ linear - y, penalty @ linear])
    best = ("identity", linear, float(residual @ residual) / 2)
    for name, (g, slope) in ACTIVATIONS.items():
        if name == "identity":
            continue

        def error(theta: np.ndarray, g: Function = g) -> np.ndarray:
            return np.concatenate([g(design @ theta) - y, penalty @ theta])

        def jacobian(theta: np.ndarray, slope: Function = slope) -> np.ndarray:
            return np.vstack([slope(design @ theta)[:, None] * design, penalty])

        for start in starts:
            fit = least_squares(error, start, jac=jacobian, method="lm", max_nfev=200)
            if fit.cost < best[2]:
                best = (name, fit.x, float(fit.cost))
    return best[0], best[1]


def back_door_levels(
    a: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    values: Sequence[float],
    rng: np.random.Generator,
    x_onset: float | None = None,
) -> tuple[str, list[float], list[float]]:
    """Nonlinear back-door prediction of the outcome level at several treatment values.

    Args:
        a: Treatment before the onset.
        x: Observed confounder before the onset.
        y: Outcome before the onset.
        values: Treatment values.
        rng: Generator of the random starts.
        x_onset: Confounder in the onset row. The treatment does not affect it.

    Returns:
        The chosen activation, one level per value averaged over the observed
        rows, and one level per value at the state of the onset row. The value
        replaces the treatment of the same step only. The average is the one
        ``LaggedBackDoorOLS`` takes. The last list is empty without
        ``x_onset``.
    """
    design = np.column_stack([np.ones(a.size - 1), a[1:], x[1:], a[:-1], x[:-1], y[:-1]])
    name, theta = fit_best_activation(design, y[1:], rng)
    g = ACTIVATIONS[name][0]
    levels, at_state = [], []
    for v in values:
        at_value = design.copy()
        at_value[:, 1] = v
        levels.append(float(np.mean(g(at_value @ theta))))
        if x_onset is not None:
            state = np.array([1.0, v, x_onset, a[-1], x[-1], y[-1]])
            at_state.append(float(g(np.atleast_1d(state @ theta))[0]))
    return name, levels, at_state


def predict_episode(ep: Episode) -> list[dict[str, object]]:
    """Predictions of the new estimators and of the two they are compared with.

    Args:
        ep: An episode of one of the four structures.

    Returns:
        One row per estimator.
    """
    structure = str(ep.structure)
    onset, a_col, y_col = onset_row(ep), treatment_col(ep), query_col(ep)
    factual = ep.x_obs.detach().cpu().numpy().astype(np.float64)
    past = factual[:onset]
    v, ref = do_value(ep), reference_do_value(ep)
    key = {"scm_id": int(ep.scm_id or 0), "structure": structure}
    rows: list[dict[str, object]] = []
    if structure in FRONT_DOOR:
        n_vars, a_want, y_want, m_col = _front_door_columns(structure)
        assert (past.shape[1], a_col, y_col) == (n_vars, a_want, y_want), key
        a, m, y = past[:, a_col], past[:, m_col], past[:, y_col]
        shipped = FrontDoorOLS()
        ours = [front_door_level(a, m, y, w, False) for w in (v, ref)]
        packaged = [shipped.predict(ep, w) for w in (v, ref)]
        # Same formula, so the lagged variant differs from the shipped
        # estimator in the added regressor and in nothing else.
        assert np.allclose(ours, packaged, rtol=0, atol=1e-9), key
        lagged = [front_door_level(a, m, y, w, True) for w in (v, ref)]
        rows += [
            {**key, "estimator": "FrontDoorOLS", "pred": packaged[0], "pred_ref": packaged[1]},
            {**key, "estimator": "FrontDoorOLS-M1", "pred": lagged[0], "pred_ref": lagged[1]},
        ]
    if structure in BACK_DOOR:
        n_vars, a_want, y_want, adjust = _back_door_columns(structure)
        assert (past.shape[1], a_col, y_col) == (n_vars, a_want, y_want), key
        (x_col,) = adjust
        rng = np.random.default_rng([SEED, key["scm_id"]])
        name, levels, at_state = back_door_levels(
            past[:, a_col],
            past[:, x_col],
            past[:, y_col],
            (v, ref),
            rng,
            x_onset=float(factual[onset, x_col]),
        )
        linear = PackageEstimator("LaggedBackDoorOLS")
        rows += [
            {
                **key,
                "estimator": "LaggedBackDoorOLS",
                "pred": linear.predict(ep, v),
                "pred_ref": linear.predict(ep, ref),
            },
            {
                **key,
                "estimator": "NonlinearBackDoor",
                "pred": levels[0],
                "pred_ref": levels[1],
                "activation": name,
            },
            {
                **key,
                "estimator": "NonlinearBackDoor-state",
                "pred": at_state[0],
                "pred_ref": at_state[1],
                "activation": name,
            },
        ]
    return rows


def predict_chunk(episodes: list[Episode]) -> list[dict[str, object]]:
    """Predict a list of episodes in one worker.

    Args:
        episodes: The episodes.

    Returns:
        The rows of :func:`predict_episode`, concatenated.
    """
    return [row for ep in episodes for row in predict_episode(ep)]


def self_test() -> None:
    """Recover known effects on long simulated histories.

    Run B: a linear front-door system whose mediator also acts one step later.
    The shipped regression must miss the effect of the same step and the longer
    set must recover it. Run C: a back-door system for each activation. The
    fitted contrast must equal the contrast of the true mechanism.

    Raises:
        AssertionError: If a check fails.
    """
    rng = np.random.default_rng(SEED)
    t = 20_000
    e = 0.3 * rng.standard_normal((t, 4))
    u, a, m, y = (np.zeros(t) for _ in range(4))
    for s in range(1, t):
        u[s] = 0.5 * u[s - 1] + e[s, 0]
        a[s] = 0.5 * a[s - 1] + 0.8 * u[s] + e[s, 1]
        m[s] = 0.5 * m[s - 1] + 0.7 * a[s] + e[s, 2]
        y[s] = 0.5 * y[s - 1] + 0.9 * m[s] - 0.6 * m[s - 1] + 0.7 * u[s] + e[s, 3]
    effect = {
        lagged: front_door_level(a, m, y, 1.0, lagged) - front_door_level(a, m, y, 0.0, lagged)
        for lagged in (False, True)
    }
    truth = 0.7 * 0.9
    print(f"self-test B: truth {truth:.3f}, shipped {effect[False]:.3f}, M1 {effect[True]:.3f}")
    assert abs(effect[True] - truth) < 0.03
    assert abs(effect[False] - truth) > 0.1

    theta = np.array([0.3, 0.8, -0.7, 0.3, 0.4, 0.4])
    for name, (g, _slope) in ACTIVATIONS.items():
        e = 0.3 * rng.standard_normal((t, 3))
        x, a, y = (np.zeros(t) for _ in range(3))
        for s in range(1, t):
            x[s] = 0.5 * x[s - 1] + e[s, 0]
            a[s] = 0.5 * a[s - 1] + 0.8 * x[s] + e[s, 1]
            row = np.array([1.0, a[s], x[s], a[s - 1], x[s - 1], y[s - 1]])
            y[s] = float(g(np.array([row @ theta]))[0]) + e[s, 2]
        chosen, levels, _ = back_door_levels(a, x, y, (1.5, -0.5), rng)
        design = np.column_stack([np.ones(t - 1), a[1:], x[1:], a[:-1], x[:-1], y[:-1]])
        true_levels = []
        for v in (1.5, -0.5):
            at_value = design.copy()
            at_value[:, 1] = v
            true_levels.append(float(np.mean(g(at_value @ theta))))
        got, want = levels[0] - levels[1], true_levels[0] - true_levels[1]
        print(f"self-test C: {name} fitted as {chosen}, contrast {got:.3f}, truth {want:.3f}")
        assert chosen == name
        assert abs(got - want) < 0.05


def main() -> None:
    """Run the self-test, then predict every episode of the four structures.

    Raises:
        AssertionError: If the self-test or the layout check fails.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--self-test", action="store_true", help="Stop after the self-test.")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    self_test()
    if args.self_test:
        return
    structures = {*FRONT_DOOR, *BACK_DOOR}
    episodes = [
        ep for ep in load_benchmark(SUITE, version=VERSION) if str(ep.structure) in structures
    ]
    target_qa(episodes, dir_target="effect")
    start = time.time()
    chunks = [episodes[k :: 8 * args.workers] for k in range(8 * args.workers)]
    with ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn")) as pool:
        rows = [row for part in pool.map(predict_chunk, chunks) for row in part]
    frame = pd.DataFrame(rows).sort_values(["estimator", "scm_id"], kind="stable")
    frame = frame.astype({"pred": np.float32, "pred_ref": np.float32})
    assert np.isfinite(frame[["pred", "pred_ref"]].to_numpy()).all()
    frame.to_parquet(args.out / "ident_v1_2_adjustment.parquet", index=False)
    print(f"{len(frame)} rows in {time.time() - start:.0f}s")
    write_json(
        args.out / "ident_v1_2_adjustment.json",
        {
            "suite": SUITE,
            "suite_version": VERSION,
            "n_episodes": len(episodes),
            "ridge": RIDGE,
            "random_starts": RANDOM_STARTS,
            "seed": SEED,
            "versions": provenance("scipy", "pandas"),
        },
    )


if __name__ == "__main__":
    main()

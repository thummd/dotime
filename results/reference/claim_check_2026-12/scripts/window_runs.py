#!/usr/bin/env python
"""How long do the continuous-time suites hold the treatment at its value?

The files of ``dot-Continuous-v1`` and ``dot-ContinuousIrregular-v1`` list one step of an
intervention, its onset. The audit of the suites (``../suite_audit_2026-12/``) therefore
reads the treatment column at that row and at no other. This script follows the column of
the intervened arm from the onset and measures the unbroken run of rows that hold the
intervention value.

It then tests every run against the window that the prior states.
``ContinuousExtendedPrior`` draws the length of a window as 10% to 30% of the time span of
the trajectory and starts it at least 30% of the span after the first observation. The
simulator holds the treatment at the rows whose time lies in the half-open window
``[t_start, t_end)``, and both edges fall between two observations. The time from the first
to the last held row is therefore shorter than the window, and the time from the row before
the run to the row after it is longer. A run contradicts the stated window if the first
exceeds 30% of the span or the second stays below 10%. A comparison of the held rows
themselves with 10% would reject correct episodes, most of all on the irregular grids, whose
gaps reach four time units.

The script reads no target. It reads the suites through ``load_benchmark``, which needs the
extras ``hf`` and ``evaluation``. Run it from the repository root with ``PYTHONPATH=src``.
It takes a few seconds::

    python results/reference/claim_check_2026-12/scripts/window_runs.py
"""

from __future__ import annotations

import inspect
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dotime.benchmarks import _SUITE_REGISTRY, load_benchmark
from dotime.continuous import ContinuousExtendedPrior

OUT = Path(__file__).resolve().parents[1]
SUITES = ("dot-Continuous-v1", "dot-ContinuousIrregular-v1")
# The prior starts a window at least this share of the span after the first observation.
# The number is a literal in ``ContinuousExtendedPrior.generate_sample`` and has no name
# that could be imported.
EARLIEST_START = 0.3


def stated_window() -> tuple[float, float]:
    """Read the bounds of the window length from the default of the prior.

    Returns:
        The smallest and the largest length of a window, as shares of the time span.
    """
    # Both release configurations build the prior with its defaults, so the default is the
    # statement that the released episodes have to meet.
    parameters = inspect.signature(ContinuousExtendedPrior.__init__).parameters
    shortest, longest = parameters["intervention_window_frac"].default
    return float(shortest), float(longest)


def extent(values: list[float]) -> dict[str, float]:
    """Give the smallest and the largest of some values.

    Args:
        values: At least one number.

    Returns:
        The two numbers under ``min`` and ``max``.
    """
    return {"min": float(np.min(values)), "max": float(np.max(values))}


def measure_suite(name: str) -> dict[str, Any]:
    """Measure the held run of every episode of one suite and test it against the window.

    Args:
        name: Name of the suite. Its current version comes from the registry.

    Returns:
        The number of episodes, the interventions by type, the length of the runs in rows,
        the share of the time span that a run covers with and without the two neighbouring
        rows, the share of the span at the onset, and the number of episodes that fail each
        test. Where the files record the last row of the window or the kind of grid, the
        result also compares the end of the run with that row and lists the runs by grid.
        Two further counts say how often the value occurs outside the run. They are no
        gates, because an equal value outside the window would be no defect of a file.

    Raises:
        AssertionError: If an onset row does not hold the value, if a run touches an end of
            the trajectory, if a run contradicts the stated window, or if a run does not end
            at the row that the files record as the end of the window.
    """
    torch.set_num_threads(1)
    version = _SUITE_REGISTRY[name].version
    shortest, longest = stated_window()
    types: Counter[str] = Counter()
    faults: Counter[str] = Counter()
    rows: list[int] = []
    inner: list[float] = []
    outer: list[float] = []
    start: list[float] = []
    by_grid: dict[str, list[int]] = {}
    recorded_end = ends_at_recorded = without_times = 0
    for episode in load_benchmark(name, version=version):
        spec = episode.intervention
        types[spec.intervention_type.value] += 1
        column = episode.x_int[:, int(spec.targets[0])]
        # The files store the value as a float64 copy of a float32 number. Cast back, the
        # comparison is exact. A tolerance would count near misses of the free dynamics.
        held = (column == torch.tensor(float(spec.values), dtype=column.dtype)).numpy()
        onset = int(spec.times[0])
        if not held[onset]:
            faults["onset_row_does_not_hold_the_value"] += 1
            continue
        length = held.size - onset if held[onset:].all() else int(np.argmin(held[onset:]))
        last = onset + length - 1
        if onset == 0 or last == held.size - 1:
            # Without a row on each side the window has no upper bound in the data.
            faults["run_touches_an_end_of_the_trajectory"] += 1
            continue
        if episode.obs_times is None:
            # A suite without stored times has a regular grid, so the row index stands for
            # the time.
            times = np.arange(held.size, dtype=np.float64)
            without_times += 1
        else:
            times = episode.obs_times.numpy().astype(np.float64)
        span = times[-1] - times[0]
        rows.append(length)
        inner.append(float((times[last] - times[onset]) / span))
        outer.append(float((times[last + 1] - times[onset - 1]) / span))
        start.append(float((times[onset] - times[0]) / span))
        faults["first_to_last_held_row_above_longest_window"] += inner[-1] > longest
        faults["with_neighbouring_rows_below_shortest_window"] += outer[-1] < shortest
        faults["onset_before_earliest_start"] += start[-1] < EARLIEST_START
        faults["row_before_the_onset_holds_the_value"] += bool(held[onset - 1])
        faults["value_again_outside_the_run"] += bool(held[:onset].any() or held[last + 1 :].any())
        if "window_end_idx" in episode.metadata:
            recorded_end += 1
            ends_at_recorded += int(episode.metadata["window_end_idx"]) == last
        if "schedule" in episode.metadata:
            by_grid.setdefault(str(episode.metadata["schedule"]), []).append(length)
    n_episodes = sum(types.values())
    gates = (
        "onset_row_does_not_hold_the_value",
        "run_touches_an_end_of_the_trajectory",
        "first_to_last_held_row_above_longest_window",
        "with_neighbouring_rows_below_shortest_window",
        "onset_before_earliest_start",
    )
    for gate in gates:
        assert faults[gate] == 0, (name, gate, faults[gate])
    # The build of the irregular suite records the last row of the window on its own, from
    # the time stamps. A run that ended elsewhere would not be the window of the episode.
    assert ends_at_recorded == recorded_end, (name, ends_at_recorded, recorded_end)
    out: dict[str, Any] = {
        "version": version,
        "n_episodes": n_episodes,
        "episodes_without_stored_times": without_times,
        "interventions": dict(sorted(types.items())),
        "run_in_rows": {"min": min(rows), "max": max(rows), "total": sum(rows)},
        "share_of_span": {
            "first_to_last_held_row": extent(inner),
            "with_neighbouring_rows": extent(outer),
            "onset_row": extent(start),
        },
        "episodes_that_contradict_the_stated_window": {gate: faults[gate] for gate in gates},
        "episodes_with_the_value_before_the_onset_row": faults[
            "row_before_the_onset_holds_the_value"
        ],
        "episodes_with_the_value_again_outside_the_run": faults["value_again_outside_the_run"],
    }
    if recorded_end:
        out["recorded_window_end"] = {
            "n_episodes": recorded_end,
            "run_ends_at_the_recorded_row": ends_at_recorded,
        }
    if by_grid:
        out["run_in_rows_by_grid"] = {
            grid: {"n_episodes": len(lengths), "min": min(lengths), "max": max(lengths)}
            for grid, lengths in sorted(by_grid.items())
        }
    return out


def main() -> None:
    """Measure both suites at the same time and write ``window_runs.json``.

    Raises:
        AssertionError: If an episode of a suite fails one of the gates.
    """
    with ProcessPoolExecutor(len(SUITES), mp_context=get_context("spawn")) as pool:
        results = list(pool.map(measure_suite, SUITES))
    shortest, longest = stated_window()
    out = {
        "exploratory": True,
        "stated_window": {
            "length_as_share_of_span": [shortest, longest],
            "earliest_start_as_share_of_span": EARLIEST_START,
        },
        "n_episodes": sum(result["n_episodes"] for result in results),
        "suites": dict(zip(SUITES, results, strict=True)),
    }
    (OUT / "window_runs.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

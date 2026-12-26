#!/usr/bin/env python
"""Which variable do ``dot-Wide-v1`` and ``dot-RegimeSwitch-v1`` query, and where?

``dotime.benchmarks.episode_from_pair`` queries the untreated variable whose two arms
differ most at the query row. Both suites are built with it, and both put the query row at
the last step of the intervention window. This script confirms the rule on every episode of
the released files. It also measures how far the rule raises the share of effects of at
least 0.1 over that of an average untreated variable.

The target statistics of both arms are logged and checked first. The script reads the
suites through ``load_benchmark``, which needs the extras ``hf`` and ``evaluation``. Run it
from the repository root with ``PYTHONPATH=src``. It takes about a minute::

    python results/reference/claim_check_2026-12/scripts/query_rule.py
"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import Any

import numpy as np
import torch
from claim_check import OUT, check_targets

from dotime.benchmarks import load_benchmark
from dotime.evaluation import DIR_ACC_EPS

SUITES = (("dot-Wide-v1", "1.0.0"), ("dot-RegimeSwitch-v1", "1.1.0"))


def check_suite(task: tuple[str, str]) -> dict[str, Any]:
    """Check the query rule on every episode of one suite.

    Args:
        task: Name and version of the suite.

    Returns:
        The number of episodes, the number that follow the rule, the number whose query sits
        at the last step of the window, the share of effects of at least 0.1 for the queried
        and for an average untreated variable, and the interventions by type.

    Raises:
        AssertionError: If a target arm is degenerate.
    """
    torch.set_num_threads(1)
    name, version = task
    y_obs, y_int, average = [], [], []
    follows = at_window_end = single = 0
    types: Counter[str] = Counter()
    for episode in load_benchmark(name, version=version):
        row, query = int(episode.query_time_idx[0]), int(episode.query_target[0])
        treated = {int(i) for i in episode.intervention.targets}
        untreated = [i for i in range(episode.x_obs.shape[1]) if i not in treated]
        effects = (episode.x_int[row] - episode.x_obs[row]).abs().numpy()
        follows += query not in treated and effects[query] == effects[untreated].max()
        at_window_end += row == max(int(t) for t in episode.intervention.times)
        single += len(untreated) == 1
        average.append(float((effects[untreated] >= DIR_ACC_EPS).mean()))
        y_obs.append(float(episode.x_obs[row, query]))
        y_int.append(float(episode.x_int[row, query]))
        types[episode.intervention.intervention_type.value] += 1
    obs, level = np.array(y_obs), np.array(y_int)
    return {
        "version": version,
        "targets": check_targets(name, obs, level),
        "n_episodes": len(average),
        "query_is_most_affected_untreated": int(follows),
        "query_at_last_step_of_window": int(at_window_end),
        "episodes_with_one_untreated_variable": int(single),
        "share_with_effect": {
            "queried_variable": float((np.abs(level - obs) >= DIR_ACC_EPS).mean()),
            "average_untreated_variable": float(np.mean(average)),
        },
        "interventions": dict(sorted(types.items())),
    }


def main() -> None:
    """Check both suites at the same time and write ``query_rule.json``."""
    with ProcessPoolExecutor(len(SUITES), mp_context=get_context("spawn")) as pool:
        results = list(pool.map(check_suite, SUITES))
    out = {"exploratory": True, "eps": DIR_ACC_EPS, "suites": {}}
    for (name, _), result in zip(SUITES, results, strict=True):
        out["suites"][name] = result
    (OUT / "query_rule.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print(json.dumps(out["suites"], indent=1))


if __name__ == "__main__":
    main()

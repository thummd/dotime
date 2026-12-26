#!/usr/bin/env python
"""Which released columns of ``dot-RegimeSwitch-v1`` does the prior mark as hidden?

The prior hides each node of a regime graph with a probability of up to 30%. Its sampler
marks a hidden node by a name that starts with ``u``. ``RegimeSwitchingSCMBuilder`` then
renames every node to ``X0..X{N-1}`` and loses the marks, so the suite releases the hidden
nodes as ordinary columns and its files cannot say which ones they are.

This script samples the graphs of all 9,999 released episodes of versions 1.0.0 and 1.1.0
again, from the seeds of the release configs, and reads the marks before they are lost. It
simulates no trajectory. A mark counts only if the sampled regime graphs are the released
ones, so an episode that version 1.1.0 drew again is matched at the attempt that was
released.

It writes the counts to ``regime_hidden_nodes.json`` and the hidden columns of every
episode, regime by regime, to one compressed file per version. Version 1.1.0 is read
through ``load_benchmark``, which needs the extras ``hf`` and ``evaluation``. Run it from
the repository root with ``PYTHONPATH=src``. It takes about a minute with eight workers::

    python results/reference/claim_check_2026-12/scripts/regime_hidden_nodes.py --workers 8
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import torch
import yaml

import dotime.prior
from dotime import DoTime
from dotime._build import episode_specs
from dotime.benchmarks import load_benchmark
from dotime.graph_meta import LaggedGraph
from dotime.regime_switching_builder import RegimeSwitchingSCMBuilder, TemporalSCMBuilder

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[2]
SUITE = "dot-RegimeSwitch-v1"
CONFIGS = {"1.0.0": "release_config.yaml", "1.1.0": "release_config_regime_v1_1.yaml"}


class GraphSampled(Exception):
    """Carries a sampled system out of the prior before anything is simulated."""


class RecordingBuilder(RegimeSwitchingSCMBuilder):
    """The builder of the regime-switching systems, which also keeps the sampled names."""

    def sample(self, generator: Any = None, num_regimes: int | None = None) -> Any:
        """Sample the system as the release did and stop there.

        Args:
            generator: Random generator of the prior.
            num_regimes: Number of regimes.

        Raises:
            GraphSampled: Always, with the system and the node names of every regime.
        """
        names: list[list[str]] = []
        original = TemporalSCMBuilder.sample

        def keep_names(builder: Any, *args: Any, **kwargs: Any) -> Any:
            """Sample one regime and keep its node names in column order."""
            scm = original(builder, *args, **kwargs)
            names.append([str(node) for node in scm.dag.topo_order])
            return scm

        TemporalSCMBuilder.sample = keep_names
        try:
            system = super().sample(generator, num_regimes)
        finally:
            TemporalSCMBuilder.sample = original
        raise GraphSampled(system, names)


def released_episodes(version: str) -> list[dict[str, Any]]:
    """Read the graph and the treated columns of every released episode.

    Args:
        version: ``"1.0.0"``, whose graphs are in a sidecar that was checked against the
            released file, or ``"1.1.0"``, whose files hold them.

    Returns:
        One record per episode with the edges of every regime, the number of columns, the
        treated columns and the regimes that the episode visits (``None`` where the files do
        not say so).
    """
    if version == "1.0.0":
        path = OUT.parent / f"{SUITE[:-3]}-v1.0.0_graph.jsonl.gz"
        with gzip.open(path, "rt") as handle:
            rows = [json.loads(line) for line in handle]
        assert all(row["verified"] for row in rows)
        return [
            {
                "edges": row["graph"]["regime_edges"],
                "n": row["graph"]["n"],
                "treated": sorted(set(row["treatment"])),
                "visited": None,
            }
            for row in rows
        ]
    return [
        {
            "edges": episode.metadata["graph"]["regime_edges"],
            "n": int(episode.x_obs.shape[1]),
            "treated": sorted({int(i) for i in episode.intervention.targets}),
            "visited": sorted(set(episode.metadata["graph"]["regime_path"])),
        }
        for episode in load_benchmark(SUITE, version=version)
    ]


def hidden_columns(task: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    """Sample the graphs of one episode again and return its hidden columns.

    Args:
        task: The build spec of the episode and its released record.

    Returns:
        The attempt that was released and, for every regime, the columns that the prior
        marks as hidden.

    Raises:
        AssertionError: If no attempt gives the released graphs.
    """
    torch.set_num_threads(1)
    spec, released = task
    dotime.prior.RegimeSwitchingSCMBuilder = RecordingBuilder
    for attempt in range(int(spec.get("stability_retries", 0)) + 1):
        # The seed rule of dotime._build, which seeds the global generator as well.
        seed = spec["seed"] if attempt == 0 else spec["seed"] * 100003 + attempt
        torch.manual_seed(seed)
        try:
            DoTime(config=spec.get("prior_config"), seed=seed).generate_regime_pair(
                T=spec["T"], num_regimes=spec["num_regimes"]
            )
        except GraphSampled as sampled:
            system, names = sampled.args
        edges = LaggedGraph.from_scm(system).to_dict()["regime_edges"]
        if json.dumps(edges) == json.dumps(released["edges"]) and len(names[0]) == released["n"]:
            hidden = [[k for k, name in enumerate(row) if name.startswith("u")] for row in names]
            return {"attempt": attempt, "hidden": hidden}
    raise AssertionError(f"episode {spec['idx']}: no attempt gives the released graphs")


def summarise(released: list[dict[str, Any]], sampled: list[dict[str, Any]]) -> dict[str, Any]:
    """Count the episodes and the columns with a hidden mark.

    Args:
        released: Records of :func:`released_episodes`.
        sampled: Results of :func:`hidden_columns` in the same order.

    Returns:
        The counts of one version. The count over visited regimes is left out where the files
        do not record the regime of a step.
    """
    counts: Counter[str] = Counter()
    for episode, result in zip(released, sampled, strict=True):
        treated, anywhere = set(episode["treated"]), set().union(*result["hidden"])
        counts["columns"] += episode["n"]
        counts["columns_marked_in_some_regime"] += len(anywhere)
        counts["episodes_with_marked_column"] += bool(anywhere)
        counts["episodes_with_untreated_marked_column"] += bool(anywhere - treated)
        counts["episodes_drawn_again"] += result["attempt"] > 0
        if episode["visited"] is not None:
            active = set().union(*(result["hidden"][r] for r in episode["visited"]))
            counts["episodes_with_untreated_column_marked_in_visited_regime"] += bool(
                active - treated
            )
    return {"n_episodes": len(released), "graphs_equal_to_released": len(sampled), **counts}


def main() -> None:
    """Count both versions and write the summary and the two lists of hidden columns."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--workers", type=int, default=8)
    workers = parser.parse_args().workers
    out: dict[str, Any] = {"exploratory": True, "suite": SUITE, "versions": {}}
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for version, file in CONFIGS.items():
            config = yaml.safe_load((ROOT / "scripts" / file).read_text())
            suite = config["suites"][SUITE]
            # The rule of scripts/build_release.py for a suite without its own seed.
            place = list(config["suites"]).index(SUITE) + 1
            seed = int(suite.get("seed", config["seed"] + 1000 * place))
            specs = episode_specs(suite, seed, 1.0)
            released = released_episodes(version)
            tasks = zip(specs, released, strict=True)
            sampled = list(pool.map(hidden_columns, tasks, chunksize=50))
            out["versions"][version] = {"suite_seed": seed, **summarise(released, sampled)}
            buffer = io.BytesIO()
            # No file name and no time in the header, so equal content gives equal bytes.
            with gzip.GzipFile(fileobj=buffer, mode="wb", filename="", mtime=0) as handle:
                for idx, result in enumerate(sampled):
                    row = {"idx": idx, "hidden_by_regime": result["hidden"]}
                    handle.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
            (OUT / f"{SUITE}-{version}_hidden_nodes.jsonl.gz").write_bytes(buffer.getvalue())
            print(version, json.dumps(out["versions"][version], indent=1), flush=True)
    (OUT / "regime_hidden_nodes.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()

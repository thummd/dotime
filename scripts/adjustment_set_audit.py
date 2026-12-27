"""Audit the adjustment sets behind the Identifiability structures by d-separation.

Backs the formulas appendix of the benchmark paper. For each named structure the
script prints the canonical column layout, every instantaneous edge, lagged cross
edge and self edge of the structure's temporal DAG, the adjustment set the shipped
``BackDoorOLS`` baseline conditions on, and whether candidate sets satisfy the
back-door criterion in an unrolled graph. It also tests the exclusion restriction
of ``X`` in the instrumental variable structure. It stores the same verdicts in
``results/reference/claim_check_2026-12/adjustment_sets.json``. A back-door set
or a front-door regression that fails is stored with one path that it leaves open.

The classical formulas are written for one time slice. The released graphs carry
autoregressive self edges and lagged cross edges, so a set that is valid in the
slice graph can leave a lagged back-door path open. The audit unrolls the graph
over three time slices, places the onset at the middle slice, and checks
d-separation with the edges out of the treatment removed, which is the graphical
form of the back-door criterion.

The front-door estimator multiplies two regression coefficients, so each of its
regressions needs a valid set of its own. The script checks both, for the shipped
regressors and with the lagged mediator added, and names a path that a set leaves
open. A short history can hide such a path, so these checks repeat over several
numbers of slices before the onset.

Run with the development environment::

    python scripts/adjustment_set_audit.py
    python scripts/adjustment_set_audit.py --out FILE

Building a :class:`~dotime.extended.TSCMPrior` draws no random numbers, so the
audit never touches an RNG stream. Rerunning the script on an unchanged tree
rewrites a byte-identical record, so ``git diff`` shows what a change of a
structure did to a verdict. ``tests/test_adjustment_set_audit.py`` compares the
stored record with a fresh audit.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from dotime.baselines import _back_door_columns, _canonical_summary_graph, _front_door_columns
from dotime.extended import TSCMPrior
from dotime.tscm_sampler import TSCMStructure

STRUCTURES = (
    "back_door",
    "observed_confounder",
    "confounder_mediator",
    "front_door",
    "mediator",
    "instrumental_variable",
    "bi_variate",
    "unobserved_confounder",
    "bow_graph",
)
ONSET = 1
SLICES = 3
# Numbers of slices before the onset over which the front-door checks repeat.
HISTORIES = (1, 2, 3, 4)
RECORD = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "reference"
    / "claim_check_2026-12"
    / "adjustment_sets.json"
)


def unroll(dag, topo: list[str], slices: int = SLICES) -> nx.DiGraph:
    """Unroll a temporal DAG over consecutive time slices.

    Args:
        dag: A :class:`~dotime.tscm_sampler.TemporalDAG` with ``G_0`` (the
            instantaneous graph) and ``G_lags`` (one adjacency matrix per lag).
        topo: Variable names in the order of the rows of the lag matrices.
        slices: Number of time slices to unroll.

    Returns:
        A directed graph whose node ``"X2"`` is variable ``X`` at slice ``2``.

    Raises:
        ValueError: If ``slices`` is smaller than one.
    """
    if slices < 1:
        raise ValueError("slices must be at least 1")
    graph = nx.DiGraph()
    inst = np.asarray(nx.to_numpy_array(dag.G_0, nodelist=topo))
    for s in range(slices):
        for i, j in zip(*np.nonzero(inst), strict=True):
            graph.add_edge(f"{topo[i]}{s}", f"{topo[j]}{s}")
        for lag, matrix in enumerate(dag.G_lags, start=1):
            if s - lag < 0:
                continue
            for i, j in zip(*np.nonzero(np.asarray(matrix)), strict=True):
                graph.add_edge(f"{topo[i]}{s - lag}", f"{topo[j]}{s}")
    return graph


def is_back_door_set(graph: nx.DiGraph, treatment: str, outcome: str, adjust: set[str]) -> bool:
    """Check the back-door criterion for one adjustment set.

    Args:
        graph: Unrolled graph from :func:`unroll`.
        treatment: Node name of the treatment, for example ``"A1"``.
        outcome: Node name of the outcome, for example ``"Y1"``.
        adjust: Node names of the candidate adjustment set.

    Returns:
        ``True`` when ``adjust`` d-separates the treatment from the outcome once
        the edges out of the treatment are deleted, which blocks every path into
        the treatment.

    Raises:
        nx.NodeNotFound: If a named node is not in the graph.
    """
    # Deleting the outgoing edges keeps exactly the paths that enter the
    # treatment, so d-separation in the pruned graph is the back-door criterion.
    pruned = graph.copy()
    pruned.remove_edges_from(list(graph.out_edges(treatment)))
    return nx.is_d_separator(pruned, {treatment}, {outcome}, adjust)


def instrument_checks(graph: nx.DiGraph, conditioning: set[str]) -> tuple[bool, bool]:
    """Relevance and exclusion of ``X`` as an instrument for ``A -> Y`` at the onset.

    Args:
        graph: Unrolled instrumental variable graph.
        conditioning: Node names conditioned on in both checks.

    Returns:
        ``(relevant, excluded)``. ``relevant`` is ``True`` when the instrument
        is d-connected to the treatment. ``excluded`` is ``True`` when the
        instrument is d-separated from the outcome after deleting the direct
        treatment to outcome edge, so no path bypasses the treatment.

    Raises:
        nx.NodeNotFound: If the onset nodes are not in the graph.
    """
    z, a, y = f"X{ONSET}", f"A{ONSET}", f"Y{ONSET}"
    relevant = not nx.is_d_separator(graph, {z}, {a}, conditioning)
    pruned = graph.copy()
    pruned.remove_edge(a, y)
    excluded = nx.is_d_separator(pruned, {z}, {y}, conditioning)
    return relevant, excluded


def open_back_door_path(
    graph: nx.DiGraph, treatment: str, outcome: str, adjust: set[str]
) -> list[str] | None:
    """Find a shortest back-door path that an adjustment set leaves open.

    A failed criterion says that some path is open but not which one. The path
    is what a reader can check by hand, so the audit prints it.

    Args:
        graph: Unrolled graph from :func:`unroll`.
        treatment: Node name of the treatment.
        outcome: Node name of the outcome.
        adjust: Node names of the adjustment set.

    Returns:
        The nodes of the path from ``treatment`` to ``outcome``, or ``None`` when
        the set blocks every back-door path. Among several open paths of the
        shortest length it is the first in the order of the node names.

    Raises:
        nx.NodeNotFound: If a named node is not in the graph.
        AssertionError: If the criterion fails and the search finds no open path,
            which would mean that the two disagree.
    """
    if is_back_door_set(graph, treatment, outcome, adjust):
        return None
    pruned = graph.copy()
    pruned.remove_edges_from(list(graph.out_edges(treatment)))
    # A collider is open when it, or a descendant of it, is adjusted for.
    opened = set(adjust).union(*(nx.ancestors(pruned, z) for z in adjust))
    skeleton = pruned.to_undirected(as_view=True)
    # Several open paths can share the shortest length. networkx lists them in an
    # order that changes with the hash seed of the interpreter, and so from run to
    # run. The stored record must not change with it, so the node names settle a tie.
    shortest: list[list[str]] = []
    for path in nx.shortest_simple_paths(nx.Graph(skeleton), treatment, outcome):
        if shortest and len(path) > len(shortest[0]):
            break
        steps = zip(path, path[1:], path[2:], strict=False)
        if all(
            (node in opened)
            if pruned.has_edge(left, node) and pruned.has_edge(right, node)
            else (node not in adjust)
            for left, node, right in steps
        ):
            shortest.append(path)
    if not shortest:
        raise AssertionError("d-separation failed without an open path")
    return min(shortest)


def relative_name(node: str, onset: int) -> str:
    """Write a node of the unrolled graph with its time relative to the onset ``T``.

    Args:
        node: Node name such as ``"M3"``, a variable letter and a slice.
        onset: Slice of the onset.

    Returns:
        Text such as ``"M_T"``, ``"M_T-1"`` or ``"M_T+1"``.
    """
    lag = onset - int(node[1:])
    return f"{node[0]}_T" + (f"-{lag}" if lag > 0 else f"+{-lag}" if lag < 0 else "")


def draw_path(graph: nx.DiGraph, path: list[str], onset: int) -> str:
    """Write a path with its arrows and with times relative to the onset ``T``.

    Args:
        graph: Unrolled graph that holds the path.
        path: Node names such as ``"M3"``.
        onset: Slice of the onset.

    Returns:
        Text such as ``"M_T <- M_T-1 <- A_T-1"``.
    """
    text = relative_name(path[0], onset)
    for u, v in pairwise(path):
        text += (" -> " if graph.has_edge(u, v) else " <- ") + relative_name(v, onset)
    return text


def front_door_checks(dag, topo: list[str], histories: tuple[int, ...] = HISTORIES):
    """Check the adjustment sets of the two front-door regressions.

    ``FrontDoorOLS`` regresses the mediator on the treatment and its own lag, and
    the outcome on the mediator, the treatment and the lagged outcome. The
    product of the two coefficients is the effect only if both sets are valid.

    Args:
        dag: A :class:`~dotime.tscm_sampler.TemporalDAG` with an observed mediator
            that responds to the treatment within the step.
        topo: Variable names in the order of the rows of the lag matrices.
        histories: Numbers of slices before the onset to check.

    Returns:
        ``{(regression, set label): (valid, open path or None)}``, where ``valid``
        holds at every history and the path is that of the shortest history that
        leaves one open.
    """
    sets = {
        ("M_T on A_T", "{M_T-1}"): ("A", "M", ("M1",)),
        ("Y_T on M_T", "{A_T, Y_T-1}"): ("M", "Y", ("A0", "Y1")),
        ("Y_T on M_T", "{A_T, Y_T-1, M_T-1}"): ("M", "Y", ("A0", "Y1", "M1")),
    }
    out: dict[tuple[str, str], tuple[bool, str | None]] = {}
    for key, (cause, effect, adjust) in sets.items():
        found = None
        for onset in histories:
            graph = unroll(dag, topo, onset + 1)
            nodes = {f"{a[0]}{onset - int(a[1:])}" for a in adjust}
            path = open_back_door_path(graph, f"{cause}{onset}", f"{effect}{onset}", nodes)
            if path is not None:
                found = draw_path(graph, path, onset)
                break
        out[key] = (found is None, found)
    return out


def audit_structure(structure: str) -> dict[str, Any]:
    """Collect the audit of one structure.

    Args:
        structure: Name of an Identifiability structure, for example ``"back_door"``.

    Returns:
        A JSON-ready record. ``columns``, ``hidden``, ``instantaneous_edges``,
        ``lagged_cross_edges``, ``self_edges`` and ``back_door_ols_set`` describe
        the graph and the shipped baseline. ``back_door_sets`` holds one entry per candidate
        set and outcome offset, with its ``variables``, the verdict ``valid`` and
        an ``open_path`` when the set leaves one. ``instrument`` holds the
        relevance and exclusion checks of the instrumental variable structure,
        and ``front_door`` the checks of the two front-door regressions. Both
        lists are empty where the checks do not apply.

    Raises:
        ValueError: If ``structure`` names no structure.
    """
    names, _summary, hidden = _canonical_summary_graph(structure)
    prior = TSCMPrior(TSCMStructure(structure), pair_mode="counterfactual")
    dag = prior.dag
    topo = list(dag.topo_order)
    graph = unroll(dag, topo)
    lag_edges = [
        (topo[i], lag, topo[j])
        for lag, matrix in enumerate(dag.G_lags, start=1)
        for i, j in zip(*np.nonzero(np.asarray(matrix)), strict=True)
    ]
    lagged = [f"{u}(t-{lag})->{v}(t)" for u, lag, v in lag_edges if u != v]
    self_edges = [f"{u}(t-{lag})->{v}(t)" for u, lag, v in lag_edges if u == v]
    _n, _a_col, _y_col, adjust_cols = _back_door_columns(structure)
    treatment = f"A{ONSET}"
    parents = sorted(p for p in graph.predecessors(treatment) if not p.startswith("U"))
    observed = [v for v in topo if v not in hidden]
    candidates: dict[str, set[str]] = {
        "empty set": set(),
        "observed parents of A_T": set(parents),
        "pre-onset history": {f"{v}{ONSET - 1}" for v in observed},
        "{Y_T-1}": {f"Y{ONSET - 1}"},
    }
    if "X" in topo:
        # The one-slice formula adjusts for X at the onset alone. Its verdict next
        # to that of the shipped baseline shows what the lagged outcome adds.
        candidates["{X_T}"] = {f"X{ONSET}"}
        candidates["{X_T, Y_T-1} (BackDoorOLS)"] = {f"X{ONSET}", f"Y{ONSET - 1}"}
    back_door = []
    for offset in (0, 1):
        outcome = f"Y{ONSET + offset}"
        for label, adjust in candidates.items():
            path = open_back_door_path(graph, treatment, outcome, adjust)
            back_door.append(
                {
                    "outcome_offset": offset,
                    "set": label,
                    "variables": sorted(relative_name(node, ONSET) for node in adjust),
                    "valid": path is None,
                    "open_path": None if path is None else draw_path(graph, path, ONSET),
                }
            )
    instrument = []
    if structure == "instrumental_variable":
        for label, cond in {
            "nothing": set(),
            "{Y_T-1}": {f"Y{ONSET - 1}"},
            "{X_T-1}": {f"X{ONSET - 1}"},
            "pre-onset history": {f"{v}{ONSET - 1}" for v in observed},
        }.items():
            relevant, excluded = instrument_checks(graph, cond)
            instrument.append({"given": label, "relevant": relevant, "excluded": excluded})
    front_door = []
    # The mediator structure reaches M one step later, so the contemporaneous
    # regressions of the front-door estimator do not describe it.
    if "M" in topo and dag.G_0.has_edge("A", "M"):
        assert names[_front_door_columns(structure)[3]] == "M"
        for (regression, adjust_label), (ok, path) in front_door_checks(dag, topo).items():
            front_door.append(
                {"regression": regression, "set": adjust_label, "valid": ok, "open_path": path}
            )
    return {
        "columns": list(names),
        "hidden": sorted(hidden),
        "instantaneous_edges": [f"{u}->{v}" for u, v in dag.G_0.edges()],
        "lagged_cross_edges": lagged,
        "self_edges": self_edges,
        "back_door_ols_set": [names[c] for c in adjust_cols],
        "back_door_sets": back_door,
        "instrument": instrument,
        "front_door": front_door,
    }


def audit() -> dict[str, Any]:
    """Collect the audit of every structure.

    Returns:
        The record that the script stores: the settings of the unrolled graph and
        the output of :func:`audit_structure` for each name in :data:`STRUCTURES`.
    """
    return {
        "generated_by": "scripts/adjustment_set_audit.py",
        "slices": SLICES,
        "onset_slice": ONSET,
        "front_door_histories": list(HISTORIES),
        "structures": {structure: audit_structure(structure) for structure in STRUCTURES},
    }


def render(record: dict[str, Any]) -> str:
    """Write the audit as the text that the script prints.

    The text is built from the record, so what a reader sees on the screen and
    what the file stores cannot differ.

    Args:
        record: Output of :func:`audit`.

    Returns:
        One block of lines per structure.
    """
    lines: list[str] = []
    for structure, entry in record["structures"].items():
        lines.append(f"\n### {structure}: columns={entry['columns']} hidden={entry['hidden']}")
        lines.append(f"  instantaneous: {entry['instantaneous_edges']}")
        lines.append(f"  lagged cross edges: {entry['lagged_cross_edges']}")
        lines.append(f"  self edges: {entry['self_edges']}")
        lines.append(f"  BackDoorOLS adjustment set (summary graph): {entry['back_door_ols_set']}")
        for check in entry["back_door_sets"]:
            tail = "" if check["open_path"] is None else f", open: {check['open_path']}"
            lines.append(
                f"  A_T -> Y_T+{check['outcome_offset']}: back-door set {check['set']:28s} "
                f"valid={check['valid']}{tail}"
            )
        for check in entry["instrument"]:
            lines.append(
                f"  X_T as instrument given {check['given']:18s}: "
                f"relevant={check['relevant']} excluded={check['excluded']}"
            )
        for check in entry["front_door"]:
            tail = "" if check["open_path"] is None else f", open: {check['open_path']}"
            lines.append(
                f"  front door, {check['regression']} given {check['set']:20s}: "
                f"valid={check['valid']}{tail}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Print the audit for every structure and store it as a record.

    Args:
        argv: Command-line arguments, ``sys.argv`` by default.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description="Audit the adjustment sets by d-separation.")
    parser.add_argument("--out", type=Path, default=RECORD, help="Output JSON path.")
    args = parser.parse_args(argv)
    record = audit()
    print(render(record))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"\n[adjustment_set_audit] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

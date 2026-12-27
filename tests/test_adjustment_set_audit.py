"""The adjustment-set verdicts that the benchmark paper cites.

The appendix on identification formulas names two open paths and the variables
that close them. These tests read the verdicts from the audit script, so a
change of a structure's graph cannot leave the text behind. The script also
stores its verdicts as a record, which the tests compare with a fresh audit.
"""

import importlib.util
import json
from itertools import groupby
from pathlib import Path

import networkx as nx
import pytest

from dotime.extended import TSCMPrior
from dotime.tscm_sampler import TSCMStructure

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "adjustment_set_audit.py"
_SPEC = importlib.util.spec_from_file_location("adjustment_set_audit", _SCRIPT)
audit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(audit)


def _dag(structure: str):
    """Temporal DAG of a named structure and its variable order."""
    dag = TSCMPrior(TSCMStructure(structure), pair_mode="counterfactual").dag
    return dag, list(dag.topo_order)


def _record() -> dict:
    """Read the stored audit record.

    Returns:
        The parsed record.

    Raises:
        pytest.skip.Exception: Where the folder of reference results is absent.
            A missing record inside that folder is a failure, not a skip.
    """
    if not audit.RECORD.parents[1].is_dir():
        pytest.skip("results/reference/ ships with the repository, not the sdist")
    return json.loads(audit.RECORD.read_text())


@pytest.mark.parametrize("structure", ["back_door", "observed_confounder", "confounder_mediator"])
@pytest.mark.parametrize("onset", audit.HISTORIES)
def test_back_door_regression_leaves_the_lagged_path_open(structure, onset):
    dag, topo = _dag(structure)
    graph = audit.unroll(dag, topo, onset + 1)
    a, y = f"A{onset}", f"Y{onset}"
    shipped = {f"X{onset}", f"Y{onset - 1}"}
    path = audit.open_back_door_path(graph, a, y, shipped)
    assert audit.draw_path(graph, path, onset) == "A_T <- A_T-1 <- X_T-1 -> Y_T"
    # The parents of the treatment close it, and so does the lagged follow-up set.
    parents = {f"X{onset}", f"A{onset - 1}"}
    assert audit.open_back_door_path(graph, a, y, parents) is None
    assert audit.is_back_door_set(graph, a, y, shipped | parents | {f"X{onset - 1}"})


@pytest.mark.parametrize(
    ("structure", "path"),
    [
        ("front_door", "M_T <- M_T-1 -> Y_T"),
        ("confounder_mediator", "M_T <- M_T-1 <- A_T-1 <- X_T-1 -> Y_T"),
    ],
)
def test_the_lagged_mediator_closes_the_front_door_regression(structure, path):
    checks = audit.front_door_checks(*_dag(structure))
    assert checks[("M_T on A_T", "{M_T-1}")] == (True, None)
    assert checks[("Y_T on M_T", "{A_T, Y_T-1}")] == (False, path)
    assert checks[("Y_T on M_T", "{A_T, Y_T-1, M_T-1}")] == (True, None)


def test_an_open_collider_counts_as_open():
    dag, topo = _dag("front_door")
    graph = audit.unroll(dag, topo, 2)
    # U is hidden, so the unadjusted treatment is confounded through it. Adjusting
    # for the outcome of the previous step does not touch that path.
    assert audit.open_back_door_path(graph, "A1", "Y1", {"Y0"}) == ["A1", "U1", "Y1"]


def test_the_stored_record_is_what_the_audit_finds():
    """The stored record equals a fresh audit, verdict for verdict and path for path."""
    # A change of a graph or of the audit must come with a rewritten record.
    assert _record() == audit.audit()


def test_equally_short_open_paths_are_settled_by_name(monkeypatch):
    """The stored path does not depend on the order in which the library lists paths.

    Args:
        monkeypatch: Replaces the path search of the library by one that turns the order round.
    """
    dag, topo = _dag("mediator")
    graph = audit.unroll(dag, topo)
    listed = nx.shortest_simple_paths

    def last_first(*args, **kwargs):
        """List the same paths with the order turned round among those of one length.

        Args:
            *args: Positional arguments of ``nx.shortest_simple_paths``.
            **kwargs: Keyword arguments of ``nx.shortest_simple_paths``.

        Yields:
            The paths of the library, shortest first.
        """
        for _length, paths in groupby(listed(*args, **kwargs), key=len):
            yield from reversed(list(paths))

    # Without adjustment two paths of five nodes are open here. The graph library
    # lists them in an order that changes with the hash seed of the interpreter,
    # so the record must not depend on which of them comes first.
    expected = ["A1", "A0", "M1", "M2", "Y2"]
    assert audit.open_back_door_path(graph, "A1", "Y2", set()) == expected
    monkeypatch.setattr(nx, "shortest_simple_paths", last_first)
    assert audit.open_back_door_path(graph, "A1", "Y2", set()) == expected


@pytest.mark.parametrize("structure", ["back_door", "observed_confounder", "confounder_mediator"])
def test_the_record_names_the_parents_and_the_open_path(structure):
    """The record holds the verdicts that the appendix states for the back-door structures.

    Args:
        structure: Name of one of the three structures that hide no variable.
    """
    entry = _record()["structures"][structure]
    # Every variable of these three structures is released, so "the parents of
    # A_T" and "the observed parents of A_T" are the same set.
    assert entry["hidden"] == []
    assert entry["lagged_cross_edges"] == ["X(t-1)->Y(t)"]
    assert sorted(entry["self_edges"]) == sorted(f"{v}(t-1)->{v}(t)" for v in entry["columns"])
    checks = {(c["set"], c["outcome_offset"]): c for c in entry["back_door_sets"]}
    for offset in (0, 1):
        parents = checks[("observed parents of A_T", offset)]
        assert parents["variables"] == ["A_T-1", "X_T"]
        assert parents["valid"]
        assert parents["open_path"] is None
    # The set of the one-slice formula and that of the shipped baseline leave
    # the same path through the previous step open.
    for label, variables in (
        ("{X_T}", ["X_T"]),
        ("{X_T, Y_T-1} (BackDoorOLS)", ["X_T", "Y_T-1"]),
    ):
        check = checks[(label, 0)]
        assert check["variables"] == variables
        assert not check["valid"]
        assert check["open_path"] == "A_T <- A_T-1 <- X_T-1 -> Y_T"


def test_the_record_names_what_the_instrument_and_the_front_door_need():
    """The record holds the verdicts that the appendix states for the two other estimators."""
    record = _record()["structures"]
    excluded = {c["given"]: c["excluded"] for c in record["instrumental_variable"]["instrument"]}
    # The instrument bypasses the treatment through its own past value.
    assert excluded == {
        "nothing": False,
        "{Y_T-1}": False,
        "{X_T-1}": True,
        "pre-onset history": True,
    }
    front = {(c["regression"], c["set"]): c for c in record["front_door"]["front_door"]}
    assert front[("Y_T on M_T", "{A_T, Y_T-1}")]["open_path"] == "M_T <- M_T-1 -> Y_T"
    assert front[("Y_T on M_T", "{A_T, Y_T-1, M_T-1}")]["valid"]

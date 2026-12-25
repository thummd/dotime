"""The adjustment-set verdicts that the benchmark paper cites.

The appendix on identification formulas names two open paths and the variables
that close them. These tests read the verdicts from the audit script, so a
change of a structure's graph cannot leave the text behind.
"""

import importlib.util
from pathlib import Path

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

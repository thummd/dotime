"""A do-value is read as the number it is, whatever type carries it.

The released arrays are float32, so a value taken from them is a numpy scalar
and not a Python float. Until the fix every reader of the do-value tested for
``(int, float)`` and took any other type for a time-varying intervention. The
regressions then plugged in the mean treatment, so the prediction ignored the
do-value, and no error said so.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import torch

from dotime import baselines
from dotime.benchmarks import Episode
from dotime.interventions import (
    InterventionSpec,
    InterventionType,
    StepIntervention,
    scalar_do_value,
)
from dotime.reference import chronos, pfn, tabpfn

ONSET = 399
DO_VALUE = 5.0

# How one number can reach an episode.
NUMBER_TYPES = {
    "int": int,
    "numpy-float64": np.float64,
    "numpy-float32": np.float32,
    "numpy-int64": np.int64,
    "array-without-axes": lambda v: np.array(v, dtype=np.float32),
    "array-with-one-entry": lambda v: np.array([v], dtype=np.float32),
    "tensor-without-axes": lambda v: torch.tensor(v, dtype=torch.float32),
    "tensor-with-one-entry": lambda v: torch.tensor([v], dtype=torch.float32),
}
# Interventions without a single value.
TIME_VARYING = {
    "profile": StepIntervention(step_time=7),
    "tensor-with-three-entries": torch.tensor([1.0, 2.0, 3.0]),
}
NO_NUMBER = {"none": None, "string": "5.0", "list": [5.0]}
# Every regression with a structure it applies to and the first row it fits.
REGRESSIONS = [
    ("NaiveOLS", "back_door", 1),
    ("BackDoorOLS", "back_door", 1),
    ("LaggedBackDoorOLS", "back_door", 1),
    ("LaggedBackDoorOLS-L3", "back_door", 3),
    ("IV2SLS", "instrumental_variable", 0),
]


def _actuator_held_for_chronos(episode: Episode) -> float:
    """Treatment level on the future rows that Chronos-2 receives.

    Args:
        episode: The episode to prepare.

    Returns:
        The level, which is the same on every future row.
    """
    pytest.importorskip("pandas")
    _context, future, _horizon = chronos._episode_frames(episode, True)
    return float(future["actuator"].iloc[-1])


# The do-value that each model receives, read back from its prepared input, and
# what stands in for a time-varying intervention. ``None`` lets the TabPFN
# evaluator predict the pre-onset mean.
ADAPTERS = {
    "DoOverTimePFN": (
        lambda ep: float(baselines._episode_to_batch(ep, 3, "cpu")["intervention_value"]),
        0.0,
    ),
    "dotime-eval-pfn": (
        lambda ep: float(pfn.episode_to_batch_interp(ep, 3, "cpu")["intervention_value"]),
        0.0,
    ),
    "dotime-eval-chronos": (_actuator_held_for_chronos, "mean"),
    "dotime-eval-tabpfn": (lambda ep: tabpfn._series(ep)[-1], None),
}


def _episode(structure: str, values: object) -> Episode:
    """A linear three-column episode with a hard intervention on the first column.

    The middle column moves the first one and the first one moves the last one,
    which serves the back-door regressions and two-stage least squares alike.

    Args:
        structure: Structure label, which decides whether a regression applies.
        values: The intervention value under test, of any type.

    Returns:
        An episode that queries the last column at the onset.
    """
    x = np.random.default_rng(0).normal(size=(ONSET + 1, 3))
    x[:, 0] += x[:, 1]
    x[:, 2] += x[:, 0]
    x_t = torch.as_tensor(x, dtype=torch.float32)
    return Episode(
        x_obs=x_t,
        x_int=x_t.clone(),
        intervention=InterventionSpec(
            targets=[0], times=[ONSET], intervention_type=InterventionType.HARD, values=values
        ),
        y_true=torch.zeros(1),
        query_target=torch.tensor([2]),
        query_time=torch.tensor([ONSET / (ONSET + 1)]),
        structure=structure,
    )


def _mean_treatment(structure: str, first_row: int) -> float:
    """Mean of the treatment over the rows that a regression fits.

    Args:
        structure: Structure label of the episode.
        first_row: First row the regression fits.

    Returns:
        The level that stands in for an intervention without a single value.
    """
    return float(_episode(structure, 0.0).x_obs[first_row:ONSET, 0].mean())


@pytest.mark.parametrize("convert", NUMBER_TYPES.values(), ids=NUMBER_TYPES.keys())
def test_scalar_do_value_returns_a_python_float(convert: Callable) -> None:
    """Readers branch on ``None`` only, so every number comes back as one type."""
    value = scalar_do_value(convert(DO_VALUE))
    assert type(value) is float
    assert value == DO_VALUE


@pytest.mark.parametrize("values", TIME_VARYING.values(), ids=TIME_VARYING.keys())
def test_scalar_do_value_is_none_for_a_time_varying_intervention(values: object) -> None:
    """The reader reports the missing number and leaves the stand-in to its caller."""
    assert scalar_do_value(values) is None


@pytest.mark.parametrize("convert", NUMBER_TYPES.values(), ids=NUMBER_TYPES.keys())
@pytest.mark.parametrize(("name", "structure", "first_row"), REGRESSIONS)
def test_regressions_read_a_do_value_of_any_number_type(
    name: str, structure: str, first_row: int, convert: Callable
) -> None:
    """The prediction depends on the do-value and not on the type that carries it."""
    model = baselines.get(name)
    expected = model.predict(_episode(structure, DO_VALUE))
    at_mean = model.predict(_episode(structure, _mean_treatment(structure, first_row)))
    # Without this distance the mean fallback would pass the test as well.
    assert abs(float(expected - at_mean)) > 1.0
    assert torch.equal(model.predict(_episode(structure, convert(DO_VALUE))), expected)


@pytest.mark.parametrize("values", TIME_VARYING.values(), ids=TIME_VARYING.keys())
@pytest.mark.parametrize(("name", "structure", "first_row"), REGRESSIONS)
def test_regressions_plug_in_the_mean_for_a_time_varying_intervention(
    name: str, structure: str, first_row: int, values: object
) -> None:
    """Without a single value the mean treatment of the fitted rows stands in, as documented."""
    model = baselines.get(name)
    at_mean = model.predict(_episode(structure, _mean_treatment(structure, first_row)))
    pred = model.predict(_episode(structure, values))
    assert float(pred) == pytest.approx(float(at_mean), abs=1e-5)


@pytest.mark.parametrize("values", NO_NUMBER.values(), ids=NO_NUMBER.keys())
@pytest.mark.parametrize(("name", "structure", "first_row"), REGRESSIONS)
def test_regressions_reject_a_do_value_that_is_no_number(
    name: str, structure: str, first_row: int, values: object
) -> None:
    """A value that cannot be read raises instead of turning into the mean treatment."""
    with pytest.raises(TypeError, match="intervention value"):
        baselines.get(name).predict(_episode(structure, values))


@pytest.mark.parametrize("convert", NUMBER_TYPES.values(), ids=NUMBER_TYPES.keys())
@pytest.mark.parametrize("adapter", ADAPTERS)
def test_model_adapters_read_a_do_value_of_any_number_type(adapter: str, convert: Callable) -> None:
    """The models receive the do-value too, whatever type carries it."""
    received, _stand_in = ADAPTERS[adapter]
    expected = received(_episode("back_door", DO_VALUE))
    # The stand-ins are 0, the mean treatment (about 0) and None.
    assert expected > 1.0
    assert received(_episode("back_door", convert(DO_VALUE))) == expected


@pytest.mark.parametrize("values", TIME_VARYING.values(), ids=TIME_VARYING.keys())
@pytest.mark.parametrize("adapter", ADAPTERS)
def test_model_adapters_keep_their_stand_in_for_a_time_varying_intervention(
    adapter: str, values: object
) -> None:
    """Published rows on time-varying interventions rest on these stand-ins."""
    received, stand_in = ADAPTERS[adapter]
    if stand_in == "mean":
        stand_in = pytest.approx(_mean_treatment("back_door", 0), abs=1e-6)
    assert received(_episode("back_door", values)) == stand_in

"""The oracle reference: rebuilt episodes, exact replay and the Monte Carlo effect.

Specs come from the release configs at a small scale, so the episodes are valid
builds of the released generators without needing the suite cache. The check
against the released rows themselves runs in ``scripts/oracle_reference.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

yaml = pytest.importorskip("yaml")

from dotime import oracle
from dotime._build import _simulate_episode, episode_specs
from dotime.continuous.continuous_scm import ContinuousSCM
from dotime.continuous.extended_prior import ContinuousExtendedPrior
from dotime.extended import TSCMPrior

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
# The methods rebuild_episode wraps for one build, recorded before any rebuild.
_WRAPPED = {
    (TSCMPrior, "generate_pair"): TSCMPrior.__dict__["generate_pair"],
    (ContinuousSCM, "simulate"): ContinuousSCM.__dict__["simulate"],
    (ContinuousExtendedPrior, "_sample_scm_context"): ContinuousExtendedPrior.__dict__[
        "_sample_scm_context"
    ],
}


def _specs(config: str, suite: str, scale: float) -> list[dict]:
    """Build specs of a released suite at ``scale`` with its release seed.

    Args:
        config: Release config file under ``scripts/``.
        suite: Suite name in that config.
        scale: Episode-count scale for ``episode_specs``.

    Returns:
        The specs.

    Raises:
        KeyError: If the suite is not in the config.
    """
    cfg_all = yaml.safe_load((_SCRIPTS / config).read_text())
    seed = int(cfg_all["seed"]) + 1000 * (list(cfg_all["suites"]).index(suite) + 1)
    return episode_specs(cfg_all["suites"][suite], seed, scale)


def _plain_build(spec: dict):
    """Run the release builder without any wrapper, restoring its global settings.

    Args:
        spec: A build spec.

    Returns:
        The built episode.

    Raises:
        ValueError: If the spec's kind is unknown to the builder.
    """
    threads = torch.get_num_threads()
    try:
        return _simulate_episode(spec)
    finally:
        torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def ident_specs() -> list[dict]:
    """Two specs per structure of dot-Identifiability-v1 1.2.0 (nine structures)."""
    return _specs("release_config_v1_2.yaml", "dot-Identifiability-v1", 2 / 1350)


@pytest.fixture(scope="module")
def cont_specs() -> list[dict]:
    """Three specs per structure of dot-Continuous-v1 1.0.0."""
    return _specs("release_config.yaml", "dot-Continuous-v1", 9 / 10000)


@pytest.fixture(scope="module")
def rebuilt(ident_specs, cont_specs) -> list[oracle.RebuiltEpisode]:
    """Every fixture spec rebuilt once."""
    return [oracle.rebuild_episode(s) for s in ident_specs + cont_specs]


def test_fixture_covers_every_structure(ident_specs, cont_specs):
    assert {s["structure"] for s in ident_specs} == {
        "bi_variate",
        "back_door",
        "observed_confounder",
        "mediator",
        "front_door",
        "confounder_mediator",
        "instrumental_variable",
        "unobserved_confounder",
        "bow_graph",
    }
    assert {s["structure"] for s in cont_specs} == {
        "back_door",
        "front_door",
        "instrumental_variable",
    }


def test_rebuild_returns_the_unwrapped_build(ident_specs, cont_specs, rebuilt):
    for spec, reb in zip(ident_specs + cont_specs, rebuilt, strict=True):
        plain = _plain_build(spec)
        for name in ("x_obs", "x_int", "y_true", "query_target", "query_time"):
            assert torch.equal(getattr(reb.episode, name), getattr(plain, name)), (
                spec["idx"],
                name,
            )
    for (owner, name), original in _WRAPPED.items():
        assert owner.__dict__[name] is original


def test_wrappers_are_restored_after_an_error(ident_specs, monkeypatch):
    def broken(spec):
        raise RuntimeError("builder failed")

    monkeypatch.setattr(oracle, "_simulate_episode", broken)
    with pytest.raises(RuntimeError, match="builder failed"):
        oracle.rebuild_episode(ident_specs[0])
    for (owner, name), original in _WRAPPED.items():
        assert owner.__dict__[name] is original


def test_rebuilt_query_and_effect_match_the_episode(rebuilt):
    for reb in rebuilt:
        ep = reb.episode
        assert reb.query_row == int(ep.query_time_idx[0])
        released_effect = float(ep.y_true[0] - ep.x_obs[reb.query_row, int(ep.query_target[0])])
        assert reb.realized_effect == pytest.approx(released_effect, abs=1e-6)
        assert reb.onset <= reb.query_row


def test_replay_reproduces_the_latent_arms(rebuilt):
    # A logic error in the continuation shows up as an O(1) gap. The tolerance
    # only absorbs last-bit differences between CPUs.
    for reb in rebuilt:
        assert oracle.replay_error(reb) <= 1e-6, (
            reb.kind,
            reb.episode.structure,
            reb.episode.scm_id,
        )


def test_oracle_is_exactly_zero_without_a_path(rebuilt):
    nulls = [
        reb
        for reb in rebuilt
        if not torch.any(reb.x_int_latent[:, reb.query_topo] != reb.x_obs_latent[:, reb.query_topo])
        and reb.episode.structure
        in {"observed_confounder", "unobserved_confounder", "back_door", "instrumental_variable"}
    ]
    kinds = {reb.kind for reb in nulls}
    assert kinds == {"identifiability", "continuous"}
    for reb in nulls:
        est = oracle.oracle_effect(reb, 64, torch.Generator().manual_seed(0))
        if reb.kind == "identifiability" and reb.episode.structure not in {
            "observed_confounder",
            "unobserved_confounder",
        }:
            continue  # a realised zero on a path need not be zero in expectation
        assert est.effect == 0.0, (reb.kind, reb.episode.structure)
        assert est.std == 0.0, (reb.kind, reb.episode.structure)


def test_oracle_is_reproducible_and_consistent(rebuilt):
    for reb in rebuilt:
        a = oracle.oracle_effect(reb, 128, torch.Generator().manual_seed(1))
        b = oracle.oracle_effect(reb, 128, torch.Generator().manual_seed(1))
        c = oracle.oracle_effect(reb, 128, torch.Generator().manual_seed(2))
        assert a == b
        assert a.n_draws == 128
        assert a.n_dropped == 0
        assert abs(a.effect - c.effect) <= 6 * (a.se**2 + c.se**2) ** 0.5 + 1e-12
        # The realised effect is one draw of the law the oracle averages over.
        if a.std > 0:
            assert abs(reb.realized_effect - a.effect) <= 8 * a.std


def test_oracle_chunks_do_not_change_the_draws(rebuilt):
    reb = next(
        r for r in rebuilt if r.kind == "identifiability" and r.episode.structure == "bi_variate"
    )
    whole = oracle.oracle_effect(reb, 96, torch.Generator().manual_seed(3), chunk=96)
    split = oracle.oracle_effect(reb, 96, torch.Generator().manual_seed(3), chunk=32)
    assert whole.n_draws == split.n_draws == 96
    assert whole.effect == pytest.approx(split.effect, abs=1e-12)


def test_unsupported_builds_raise(ident_specs):
    with pytest.raises(NotImplementedError):
        oracle.rebuild_episode({"kind": "generic", "idx": 0, "seed": 1, "T": 50})
    with pytest.raises(ValueError, match="counterfactual"):
        oracle.rebuild_episode({**ident_specs[0], "pair_mode": "interventional"})
    with pytest.raises(NotImplementedError):
        oracle.rebuild_episode({**ident_specs[0], "observation": {}})
    with pytest.raises(ValueError, match="n_draws"):
        oracle.oracle_effect(oracle.rebuild_episode(ident_specs[0]), 1)

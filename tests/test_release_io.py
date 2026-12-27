"""Tests for the frozen-suite on-disk schema and intervention serialization."""

from __future__ import annotations

import json

import pytest
import torch

from dotime import DoTime, baselines, evaluation
from dotime.interventions import (
    InterventionSpec,
    InterventionType,
    RampIntervention,
    SineIntervention,
    StepIntervention,
    TrajectoryIntervention,
)

pytest.importorskip("pyarrow", reason="frozen-suite IO needs the evaluation extra")

from dotime import _release_io
from dotime.benchmarks import (
    SuiteMetadata,
    episode_from_pair,
)


def test_intervention_spec_roundtrip_scalar_and_profile():
    spec = InterventionSpec(
        targets=[1, 2], times=[10, 11, 12], intervention_type=InterventionType.HARD, values=3.5
    )
    back = InterventionSpec.from_dict(spec.to_dict())
    assert back.targets == spec.targets
    assert back.times == spec.times
    assert back.intervention_type == spec.intervention_type
    assert back.values == pytest.approx(3.5)

    prof = InterventionSpec(
        targets=[0],
        times=[5],
        intervention_type=InterventionType.TIME_VARYING,
        values=StepIntervention(step_time=7),
    )
    back2 = InterventionSpec.from_dict(prof.to_dict())
    assert isinstance(back2.values, StepIntervention)
    assert back2.values.step_time == 7


def test_intervention_spec_tensor_roundtrip():
    spec = InterventionSpec(
        targets=[0],
        times=[1, 2],
        intervention_type=InterventionType.SOFT,
        values=torch.tensor([1.0, 2.0, 3.0]),
    )
    back = InterventionSpec.from_dict(spec.to_dict())
    assert torch.allclose(back.values, spec.values)


@pytest.mark.parametrize(
    "profile",
    [
        StepIntervention(step_time=100),
        RampIntervention(start_time=98, intervention_length=4),
        SineIntervention(start_time=98, freq=0.7),
        TrajectoryIntervention({98: 1.5, 99: -2.0, 100: 0.25, 101: 3.0}),
    ],
    ids=lambda profile: type(profile).__name__,
)
def test_profile_keeps_its_values_through_json(profile):
    """A suite row stores the intervention as JSON, whose object keys are always text."""
    times = [98, 99, 100, 101]
    spec = InterventionSpec([0], times, InterventionType.TIME_VARYING, profile)
    text = json.dumps(spec.to_dict())
    back = InterventionSpec.from_dict(json.loads(text))
    assert back.values == profile
    assert [back.values(t) for t in times] == [profile(t) for t in times]
    # Writing a loaded episode again must reproduce the stored text.
    assert json.dumps(back.to_dict()) == text


def test_trajectory_profile_reads_text_steps_and_rejects_other_text():
    profile = TrajectoryIntervention({"7": 1.5, 8: -2.0})
    assert [profile(t) for t in (6, 7, 8, 9)] == [0.0, 1.5, -2.0, 0.0]
    with pytest.raises(ValueError, match="invalid literal"):
        TrajectoryIntervention({"onset": 1.0})


def test_loaded_profile_equals_the_treated_column(tmp_path):
    """After loading, a time-varying do-value is still the path that the treatment took."""
    # The legacy noise path draws from the global torch RNG, so pin it as well. With
    # these seeds the first 12 pairs hold every kind of profile.
    torch.manual_seed(0)
    prior = DoTime(seed=19)
    by_kind = {}
    for i in range(60):
        x_obs, x_int, spec, _scm = prior.generate_pair(T=60)
        # A diverged arm is stored as zeros, so its treated column says nothing.
        if spec.intervention_type is InterventionType.TIME_VARYING and x_int.any():
            by_kind.setdefault(type(spec.values), episode_from_pair(x_obs, x_int, spec, scm_id=i))
        if len(by_kind) == 4:
            break
    kinds = {StepIntervention, RampIntervention, SineIntervention, TrajectoryIntervention}
    assert set(by_kind) == kinds
    episodes = list(by_kind.values())
    meta = SuiteMetadata(
        name="TV",
        version="1.0.0",
        zenodo_record_id="LOCAL",
        doi="",
        description="time-varying",
        n_episodes=len(episodes),
    )
    _release_io.write_suite(meta, episodes, tmp_path / "TV", package_version="0", seed=0)
    for ep in _release_io.read_suite(meta, tmp_path / "TV"):
        spec = ep.intervention
        path = torch.tensor([spec.values(t) for t in spec.times], dtype=torch.float32)
        for target in spec.targets:
            assert torch.equal(ep.x_int[spec.times, target], path), type(spec.values).__name__


def _make_suite(tmp_path, n=10):
    prior = DoTime(seed=3)
    eps = []
    for i in range(n):
        x_obs, x_int, iv, _scm = prior.generate_pair(T=60)
        eps.append(
            episode_from_pair(
                x_obs, x_int, iv, structure="back_door" if i % 2 else "front_door", scm_id=i
            )
        )
    meta = SuiteMetadata(
        name="RT",
        version="1.0.0",
        zenodo_record_id="LOCAL",
        doi="",
        description="round-trip",
        n_episodes=n,
        structures=("back_door", "front_door"),
    )
    suite_dir = tmp_path / "RT-1.0.0"
    _release_io.write_suite(meta, eps, suite_dir, package_version="0.1.0", seed=3)
    return meta, eps, suite_dir


def test_suite_write_read_exact(tmp_path):
    meta, eps, suite_dir = _make_suite(tmp_path)
    assert (suite_dir / "manifest.json").exists()
    suite = _release_io.read_suite(meta, suite_dir)
    assert len(suite) == len(eps)
    for orig, got in zip(eps, suite, strict=True):
        assert torch.allclose(orig.x_obs, got.x_obs)
        assert torch.allclose(orig.x_int, got.x_int)
        assert torch.allclose(orig.y_true, got.y_true)
        assert orig.structure == got.structure
        assert orig.intervention.targets == got.intervention.targets


def test_oracle_exact_on_reloaded_suite(tmp_path):
    meta, _eps, suite_dir = _make_suite(tmp_path)
    suite = _release_io.read_suite(meta, suite_dir)
    results = evaluation.evaluate(baselines.get("Oracle"), suite)
    assert results.pooled["rmse"] == pytest.approx(0.0, abs=1e-5)


def test_generate_cli_parquet_flags_zeroed_arms(tmp_path):
    """``dotime-generate`` parquet output flags pairs with either arm zeroed."""
    from dotime._build import arms_zeroed
    from dotime.cli import generate_main

    # The legacy noise path draws from the global torch RNG, so pin it: with
    # this seed, 6 of the 12 pairs come back zeroed.
    torch.manual_seed(0)
    out = tmp_path / "gen.parquet"
    assert generate_main(["-n", "12", "-T", "60", "-o", str(out), "--seed", "0"]) == 0
    meta = SuiteMetadata(
        name="gen", version="0.0.0", zenodo_record_id="LOCAL", doi="", description="", n_episodes=12
    )
    suite = _release_io.read_suite(meta, tmp_path / "gen")
    flags = [ep.metadata["diverged"] for ep in suite]
    assert flags == [arms_zeroed(ep.x_obs, ep.x_int) for ep in suite]
    assert any(flags)
    assert not all(flags)


def test_checksum_mismatch_detected(tmp_path):
    meta, _eps, suite_dir = _make_suite(tmp_path)
    shard = suite_dir / "shard-0000.parquet"
    shard.write_bytes(shard.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        _release_io.read_suite(meta, suite_dir)

"""Oracle reference for the paired effect of a frozen-suite episode.

A frozen DoTime suite stores the two arms of each episode, not the structural
causal model (SCM) that generated them. :func:`rebuild_episode` regenerates an
episode from its build spec with the release builder and keeps what the builder
computes and then discards: the SCM, the realised latent arms with their hidden
variables, the intervention and the realised noise.

:func:`oracle_effect` then estimates the oracle's implied effect: the expected
paired effect at the query, given the full latent state just before the onset.
It continues both arms from that state with fresh noise, shared by the two arms
within each draw, and averages the paired effect over the draws. A forecaster
queried at the onset has the same information minus the hidden variables, so the
gap between its error and the oracle's error is the part that better models
could close. The oracle conditions on hidden confounders too. In structures
with hidden variables it is therefore a lower bound on what an estimator that
sees only the observed history can reach.

:func:`replay_error` runs the same continuation with the realised noise. It must
reproduce the released arms, which is the check that the continuation follows
the generator.

Supported builds pair their arms through one shared noise realisation: the
identifiability generator with ``pair_mode: counterfactual`` (versions 1.1.0 and
later of dot-Identifiability-v1) and the continuous generator (dot-Continuous-v1).
"""

from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

from dotime._build import _simulate_episode
from dotime.benchmarks import Episode
from dotime.continuous.continuous_scm import (
    ContinuousIntervention,
    ContinuousSCM,
    InterventionKind,
)
from dotime.continuous.extended_prior import ContinuousExtendedPrior
from dotime.extended import TSCMPrior
from dotime.interventions import InterventionSpec, InterventionType
from dotime.temporal_scm import TemporalSCM
from dotime.utils import clip_values

__all__ = [
    "SUPPORTED_KINDS",
    "OracleEstimate",
    "RebuiltEpisode",
    "oracle_effect",
    "rebuild_episode",
    "replay_error",
]

#: Build kinds whose arms share one noise realisation and can be rebuilt.
SUPPORTED_KINDS = ("identifiability", "continuous")


@dataclass(frozen=True)
class _Call:
    """One recorded method call: the instance, its arguments and its result."""

    instance: Any
    args: tuple
    kwargs: dict
    result: Any


@contextmanager
def _recorded(owner: type, name: str) -> Iterator[list[_Call]]:
    """Record every call of a method defined on ``owner`` inside the block.

    The release builder creates its generator objects internally, so their
    class is the only place to observe what they compute. The wrapper calls the
    original method unchanged and appends to a list, so the builder's random
    streams and outputs are those of an unwrapped run. The original is restored
    on exit, also after an error.

    Args:
        owner: The class that defines the method.
        name: The method name, looked up in ``owner.__dict__``.

    Returns:
        A context manager that yields the list of recorded calls.

    Raises:
        KeyError: If ``owner`` does not itself define ``name``.
    """
    original = owner.__dict__[name]
    calls: list[_Call] = []

    @functools.wraps(original)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(self, *args, **kwargs)
        calls.append(_Call(self, args, kwargs, result))
        return result

    setattr(owner, name, wrapper)
    try:
        yield calls
    finally:
        setattr(owner, name, original)


@dataclass
class RebuiltEpisode:
    """One rebuilt episode with its generating model and realised latent arms.

    Attributes:
        episode: The episode as the release builder produces it.
        kind: The build kind, ``"identifiability"`` or ``"continuous"``.
        model: The generating SCM, with variables in topological order.
        x_obs_latent: Observational arm of shape ``(T, N)`` in topological
            order, hidden variables included.
        x_int_latent: Interventional arm, same layout.
        intervention: The intervention, in topological indices.
        noise: The realised noise. A ``{variable: (T + burn_in,)}`` mapping for
            the identifiability generator, a ``(fine_steps, N)`` table of
            standard normal increments for the continuous one.
        canonical_perm: ``canonical_perm[c]`` is the topological index of
            released column ``c``.
        onset: First row at which the intervention acts.
        query_row: Row of the query.
        query_topo: Topological index of the queried variable.
        burn_in: Identifiability generator only. Steps simulated before row 0.
        times: Continuous generator only. Observation times of shape ``(T,)``.
        dts: Continuous generator only. Gaps between observation times.
        num_substeps: Continuous generator only. Euler-Maruyama substeps per
            observation gap.
    """

    episode: Episode
    kind: str
    model: TemporalSCM | ContinuousSCM
    x_obs_latent: torch.Tensor
    x_int_latent: torch.Tensor
    intervention: InterventionSpec | ContinuousIntervention
    noise: dict[str, torch.Tensor] | torch.Tensor
    canonical_perm: list[int]
    onset: int
    query_row: int
    query_topo: int
    burn_in: int = 0
    times: torch.Tensor | None = None
    dts: torch.Tensor | None = None
    num_substeps: int = 1

    @property
    def realized_effect(self) -> float:
        """The paired effect at the query, read from the realised latent arms.

        Returns:
            ``x_int - x_obs`` at the query row and variable, as released.
        """
        q, v = self.query_row, self.query_topo
        return float(self.x_int_latent[q, v] - self.x_obs_latent[q, v])


@dataclass(frozen=True)
class OracleEstimate:
    """Monte Carlo estimate of the oracle's implied effect for one episode.

    Attributes:
        effect: Mean paired effect at the query over the kept draws.
        std: Standard deviation of the per-draw paired effect, the spread of
            the effect given the full latent state before the onset.
        se: Monte Carlo standard error of ``effect``.
        n_draws: Number of draws kept.
        n_dropped: Number of draws dropped because a value was not finite.
    """

    effect: float
    std: float
    se: float
    n_draws: int
    n_dropped: int


def rebuild_episode(spec: dict) -> RebuiltEpisode:
    """Regenerate one episode with the release builder and keep its model.

    Args:
        spec: One build spec as :func:`dotime._build.episode_specs` returns it
            for a suite config and its suite seed.

    Returns:
        The rebuilt episode with its SCM, latent arms, intervention and noise.

    Raises:
        NotImplementedError: If the spec's kind is not in
            :data:`SUPPORTED_KINDS`, or if it carries an observation model.
        ValueError: If the build does not pair its arms through shared noise,
            or if the captured arms do not reproduce the built episode.
    """
    kind = spec.get("kind")
    if kind not in SUPPORTED_KINDS:
        raise NotImplementedError(f"the oracle supports the kinds {SUPPORTED_KINDS}, got {kind!r}")
    if "observation" in spec:
        raise NotImplementedError("observed suites add measurement noise after the build")
    if kind == "identifiability" and spec.get("pair_mode", "interventional") != "counterfactual":
        raise ValueError("the oracle needs shared-noise pairs (pair_mode: counterfactual)")
    threads = torch.get_num_threads()
    try:
        # The builder silences RuntimeWarnings and pins one thread for its
        # worker pools. Both settings are process-wide, so they are restored.
        with warnings.catch_warnings():
            if kind == "identifiability":
                with _recorded(TSCMPrior, "generate_pair") as pairs:
                    episode = _simulate_episode(spec)
                return _discrete_rebuild(episode, pairs)
            with (
                _recorded(ContinuousExtendedPrior, "_sample_scm_context") as contexts,
                _recorded(ContinuousSCM, "simulate") as simulations,
            ):
                episode = _simulate_episode(spec)
            return _continuous_rebuild(episode, contexts, simulations)
    finally:
        torch.set_num_threads(threads)


def _check_release_columns(
    episode: Episode,
    x_obs_latent: torch.Tensor,
    x_int_latent: torch.Tensor,
    canonical_perm: list[int],
    hidden_topo: list[int],
) -> None:
    """Verify that the captured latent arms are the arms of the built episode.

    The release puts the topological columns in canonical order and zeroes the
    hidden variables, so after that transform the latent arms must equal the
    released arms bit for bit.

    Args:
        episode: The built episode.
        x_obs_latent: Captured observational arm, topological order.
        x_int_latent: Captured interventional arm, topological order.
        canonical_perm: Topological index of each released column.
        hidden_topo: Topological indices of the hidden variables.

    Returns:
        None.

    Raises:
        ValueError: If either arm differs from the built episode.
    """
    hidden_canon = [canonical_perm.index(h) for h in hidden_topo]
    for name, latent, released in (
        ("x_obs", x_obs_latent, episode.x_obs),
        ("x_int", x_int_latent, episode.x_int),
    ):
        view = latent[:, canonical_perm].clone()
        view[:, hidden_canon] = 0.0
        if view.shape != released.shape or not torch.equal(view.to(released.dtype), released):
            raise ValueError(
                f"episode {episode.scm_id}: the captured {name} does not reproduce the built episode"
            )


def _query(episode: Episode, canonical_perm: list[int]) -> tuple[int, int]:
    """Return the query row and the topological index of the queried variable.

    Args:
        episode: The built episode, with one query.
        canonical_perm: Topological index of each released column.

    Returns:
        ``(query_row, query_topo)``.

    Raises:
        ValueError: If the episode has more than one query.
    """
    if episode.query_target.numel() != 1:
        raise ValueError(f"episode {episode.scm_id} has {episode.query_target.numel()} queries")
    query_row = int(episode.query_time_idx[0])
    return query_row, canonical_perm[int(episode.query_target[0])]


def _discrete_rebuild(episode: Episode, pairs: list[_Call]) -> RebuiltEpisode:
    """Assemble a rebuilt identifiability episode from the recorded pair draws.

    The builder keeps the last pair it drew, so the last recorded call of
    :meth:`TSCMPrior.generate_pair` holds the released arms.

    Args:
        episode: The built episode.
        pairs: Recorded calls of :meth:`TSCMPrior.generate_pair`.

    Returns:
        The rebuilt episode.

    Raises:
        NotImplementedError: If the structure has an exogenous driver, whose
            series enters through the frozen noise.
        ValueError: If no pair was drawn, the noise was not frozen, or the
            captured arms do not reproduce the episode.
    """
    if not pairs:
        raise ValueError("the build drew no pair through TSCMPrior.generate_pair")
    last = pairs[-1]
    prior = last.instance
    if getattr(prior, "driver", None) is not None:
        raise NotImplementedError("driven structures carry their driver series in the noise")
    x_obs, x_int, intervention, scm = last.result
    noise = getattr(scm, "_frozen_noise", None)
    if noise is None:
        raise ValueError("the build froze no noise, so its arms do not share one realisation")
    perm = list(prior.canonical_perm)
    _check_release_columns(episode, x_obs, x_int, perm, list(prior.hidden_vars))
    onset = min(intervention.times)
    if onset != int(episode.intervention.times[0]):
        raise ValueError(f"episode {episode.scm_id}: onset {onset} differs from the release")
    query_row, query_topo = _query(episode, perm)
    return RebuiltEpisode(
        episode=episode,
        kind="identifiability",
        model=scm,
        x_obs_latent=x_obs,
        x_int_latent=x_int,
        intervention=intervention,
        noise=noise,
        canonical_perm=perm,
        onset=onset,
        query_row=query_row,
        query_topo=query_topo,
        burn_in=int(prior.burn_in),
    )


def _continuous_rebuild(
    episode: Episode,
    contexts: list[_Call],
    simulations: list[_Call],
) -> RebuiltEpisode:
    """Assemble a rebuilt continuous episode from the recorded simulations.

    The generator simulates the observational arm and then the interventional
    arm on one noise table, so the last two recorded calls of
    :meth:`ContinuousSCM.simulate` hold the released arms.

    Args:
        episode: The built episode.
        contexts: Recorded calls of
            :meth:`ContinuousExtendedPrior._sample_scm_context`.
        simulations: Recorded calls of :meth:`ContinuousSCM.simulate`.

    Returns:
        The rebuilt episode.

    Raises:
        ValueError: If the calls do not form one shared-noise pair, or if the
            captured arms do not reproduce the episode.
    """
    if not contexts or len(simulations) < 2:
        raise ValueError("the build did not sample a context and simulate two arms")
    ctx = contexts[-1].result
    obs_call, int_call = simulations[-2], simulations[-1]
    scm = obs_call.instance
    if scm is not ctx.scm or int_call.instance is not scm:
        raise ValueError("the two simulations did not run on the sampled SCM")
    if (
        obs_call.kwargs.get("intervention") is not None
        or int_call.kwargs.get("intervention") is None
    ):
        raise ValueError("expected an observational and then an interventional simulation")
    if int_call.kwargs.get("noise") is not obs_call.kwargs.get("noise"):
        raise ValueError("the two arms do not share one noise table")
    noise = obs_call.kwargs.get("noise")
    if not isinstance(noise, torch.Tensor):
        raise ValueError("the arms drew no shared noise table")
    if obs_call.kwargs.get("x0") is not None:
        raise ValueError("the continuation assumes the generator's zero initial state")
    times, dts = obs_call.args[0], obs_call.args[1]
    x_obs, x_int = obs_call.result[1], int_call.result[1]
    perm = list(ctx.canonical_perm)
    _check_release_columns(episode, x_obs, x_int, perm, list(ctx.hidden_vars_topo))
    query_row, query_topo = _query(episode, perm)
    return RebuiltEpisode(
        episode=episode,
        kind="continuous",
        model=scm,
        x_obs_latent=x_obs,
        x_int_latent=x_int,
        intervention=int_call.kwargs["intervention"],
        noise=noise,
        canonical_perm=perm,
        onset=int(episode.intervention.times[0]),
        query_row=query_row,
        query_topo=query_topo,
        times=times,
        dts=dts,
        num_substeps=int(obs_call.kwargs.get("num_substeps", 1)),
    )


def _discrete_continuation(
    reb: RebuiltEpisode, noise: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run both arms over rows ``onset`` to ``query_row`` from the realised history.

    Each row and variable repeats one step of :meth:`TemporalSCM._simulate`,
    with the same mechanism, parent order, clipping and intervention rules,
    batched over draws. The two arms are stacked in one batch so that every
    mechanism runs once per row.

    Args:
        reb: A rebuilt identifiability episode.
        noise: ``{variable: (B, steps)}`` exogenous noise for the continued rows.

    Returns:
        The observational and the interventional rows, each ``(B, steps, N)``.

    Raises:
        TypeError: If the model is not a :class:`TemporalSCM`.
    """
    scm = reb.model
    if not isinstance(scm, TemporalSCM):
        raise TypeError("the identifiability continuation needs a TemporalSCM")
    iv = reb.intervention
    assert isinstance(iv, InterventionSpec)
    topo, lags = scm._topo, scm._K
    t0, q = reb.onset, reb.query_row
    batch = next(iter(noise.values())).shape[0]
    buf = torch.empty(2 * batch, lags + q - t0 + 1, len(topo), dtype=scm.dtype, device=scm.device)
    # The first ``lags`` rows hold the realised history the mechanisms read.
    buf[:, :lags] = reb.x_obs_latent[t0 - lags : t0].to(buf)
    targets, times, values = set(iv.targets), set(iv.times), iv.values
    for t in range(t0, q + 1):
        r = lags + t - t0
        for i, v in enumerate(topo):
            eps = noise[v][:, t - t0].to(buf)
            instant = {p: buf[:, r, idx] for p, idx in scm._instant_parent_pairs[i]}
            lagged = [
                {p: buf[:, r - k - 1, idx] for p, idx in pairs_k}
                for k, pairs_k in enumerate(scm._lagged_parent_pairs[i])
            ]
            value = scm.mechanisms[v](instant, lagged, torch.cat([eps, eps]))
            active = i in targets and t in times
            if active and iv.intervention_type == InterventionType.SOFT:
                assert not callable(values)
                value = torch.cat([value[:batch], value[batch:] + values])
            buf[:, r, i] = clip_values(value)
            # The generator writes a hard or time-varying value unclipped.
            if active and iv.intervention_type == InterventionType.HARD:
                assert not callable(values)
                buf[batch:, r, i] = values
            elif active and iv.intervention_type == InterventionType.TIME_VARYING:
                assert callable(values)
                buf[batch:, r, i] = values(t)
    return buf[:batch, lags:], buf[batch:, lags:]


def _continuous_step(
    scm: ContinuousSCM,
    drifts: Sequence[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]],
    x: torch.Tensor,
    dt: torch.Tensor,
    eps: torch.Tensor,
    iv: ContinuousIntervention,
    t_next: float,
    batch: int,
) -> torch.Tensor:
    """Advance both stacked arms by one Euler-Maruyama step.

    Repeats :meth:`ContinuousSCM._step` with the interventional arm in the
    second half of the batch.

    Args:
        scm: The continuous SCM.
        drifts: Each mechanism's ``drift``, vectorised over the batch.
        x: Current states, ``(2B, N)``, observational arm first.
        dt: Fine step size.
        eps: Standard normal increments, ``(2B, N)``.
        iv: The intervention.
        t_next: Time at the end of the step, where the intervention is read.
        batch: ``B``, the number of draws per arm.

    Returns:
        The states after the step, ``(2B, N)``.

    Raises:
        IndexError: If a mechanism names a parent outside the state.
    """
    x_new = torch.empty_like(x)
    active = iv.is_active(t_next)
    for v, mech in enumerate(scm.mechanisms):
        parents = list(mech.parents)
        x_par = x[:, parents] if parents else x.new_empty((x.shape[0], 0))
        drift = drifts[v](x[:, v], x_par)
        hit = active and iv.target == v
        if hit and iv.kind is InterventionKind.SOFT:
            drift = torch.cat([drift[:batch], drift[batch:] + float(iv.eval_value(t_next))])
        x_new[:, v] = x[:, v] + drift * dt + mech.sigma * torch.sqrt(dt) * eps[:, v]
        if hit and iv.kind in (InterventionKind.HARD, InterventionKind.TIME_VARYING):
            x_new[batch:, v] = float(iv.eval_value(t_next))
    return x_new


def _continuous_continuation(
    reb: RebuiltEpisode, noise: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run both arms from the last row before the onset to the query row.

    The state of the continuous SCM is Markov on the fine grid, so the
    continuation restarts from the latent state at row ``onset - 1`` and
    repeats the fine-grid loop of :meth:`ContinuousSCM.simulate`. Each
    mechanism's ``drift`` is vectorised over the draws with
    :func:`torch.func.vmap`, which keeps the mechanism code as the single source
    of the dynamics.

    Args:
        reb: A rebuilt continuous episode.
        noise: ``(B, fine_steps, N)`` standard normal increments for the fine
            steps from row ``onset - 1`` to the query row.

    Returns:
        The observational and the interventional states at rows ``onset`` to
        ``query_row``, each ``(B, rows, N)``.

    Raises:
        TypeError: If the model is not a :class:`ContinuousSCM`.
    """
    scm = reb.model
    if not isinstance(scm, ContinuousSCM):
        raise TypeError("the continuous continuation needs a ContinuousSCM")
    iv = reb.intervention
    assert isinstance(iv, ContinuousIntervention)
    assert reb.times is not None
    assert reb.dts is not None
    start, q, m = max(reb.onset - 1, 0), reb.query_row, reb.num_substeps
    batch = noise.shape[0]
    x = reb.x_obs_latent[start].expand(2 * batch, -1).clone()
    drifts = [torch.func.vmap(mech.drift) for mech in scm.mechanisms]
    rows = []
    for i in range(start, q):
        fine_dt = reb.dts[i] / m
        t_i = float(reb.times[i].item())
        for k in range(m):
            # Same time convention as simulate(): the end of the substep, with
            # the last substep snapped to the next observation time.
            t_fine = (
                float(reb.times[i + 1].item())
                if k == m - 1
                else t_i + (k + 1) * float(fine_dt.item())
            )
            eps = noise[:, (i - start) * m + k].to(x)
            x = _continuous_step(scm, drifts, x, fine_dt, torch.cat([eps, eps]), iv, t_fine, batch)
        rows.append(x)
    if not rows:
        empty = x.new_empty((batch, 0, x.shape[1]))
        return empty, empty
    states = torch.stack(rows, dim=1)
    return states[:batch], states[batch:]


def _continued_rows(reb: RebuiltEpisode) -> slice:
    """Rows of the latent arms that the continuation reproduces.

    Args:
        reb: A rebuilt episode.

    Returns:
        ``onset..query_row`` for the identifiability generator and
        ``max(onset - 1, 0) + 1..query_row`` for the continuous one.

    Raises:
        ValueError: If the episode kind is not supported.
    """
    if reb.kind == "identifiability":
        return slice(reb.onset, reb.query_row + 1)
    if reb.kind == "continuous":
        return slice(max(reb.onset - 1, 0) + 1, reb.query_row + 1)
    raise ValueError(f"unsupported kind {reb.kind!r}")


def _continue(
    reb: RebuiltEpisode, noise: dict[str, torch.Tensor] | torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch the continuation on the episode kind.

    Args:
        reb: A rebuilt episode.
        noise: Noise in the layout of the episode kind.

    Returns:
        The observational and interventional continued rows, each ``(B, rows, N)``.

    Raises:
        ValueError: If the episode kind is not supported.
    """
    if reb.kind == "identifiability":
        assert isinstance(noise, dict)
        return _discrete_continuation(reb, noise)
    if reb.kind == "continuous":
        assert isinstance(noise, torch.Tensor)
        return _continuous_continuation(reb, noise)
    raise ValueError(f"unsupported kind {reb.kind!r}")


def _realized_noise(reb: RebuiltEpisode) -> dict[str, torch.Tensor] | torch.Tensor:
    """The realised noise of the continued rows, as a batch of one.

    Args:
        reb: A rebuilt episode.

    Returns:
        Noise in the layout that :func:`_continue` expects, with ``B = 1``.

    Raises:
        ValueError: If the episode kind is not supported.
    """
    if reb.kind == "identifiability":
        assert isinstance(reb.noise, dict)
        lo, hi = reb.burn_in + reb.onset, reb.burn_in + reb.query_row + 1
        return {v: n[lo:hi].unsqueeze(0) for v, n in reb.noise.items()}
    if reb.kind == "continuous":
        assert isinstance(reb.noise, torch.Tensor)
        start = max(reb.onset - 1, 0)
        return reb.noise[start * reb.num_substeps : reb.query_row * reb.num_substeps].unsqueeze(0)
    raise ValueError(f"unsupported kind {reb.kind!r}")


def _fresh_noise(
    reb: RebuiltEpisode, n: int, generator: torch.Generator | None
) -> dict[str, torch.Tensor] | torch.Tensor:
    """Draw fresh noise for the continued rows from the generator's noise law.

    Args:
        reb: A rebuilt episode.
        n: Number of draws.
        generator: Torch RNG for the draws.

    Returns:
        Noise in the layout that :func:`_continue` expects, with ``B = n``.

    Raises:
        ValueError: If the episode kind is not supported.
    """
    if reb.kind == "identifiability":
        scm = reb.model
        assert isinstance(scm, TemporalSCM)
        steps = reb.query_row - reb.onset + 1
        return {
            v: scm.noise[v].sample_shape((n, steps), generator=generator).to(scm.dtype)
            for v in scm._topo
        }
    if reb.kind == "continuous":
        fine = (reb.query_row - max(reb.onset - 1, 0)) * reb.num_substeps
        shape = (n, fine, reb.x_obs_latent.shape[1])
        return torch.randn(shape, generator=generator, dtype=reb.x_obs_latent.dtype)
    raise ValueError(f"unsupported kind {reb.kind!r}")


# The mechanisms hold trainable parameters. The generator samples under
# no_grad, and so do the continuations, which also keeps them fast.
@torch.no_grad()
def replay_error(reb: RebuiltEpisode) -> float:
    """Largest gap between the continuation under the realised noise and the latent arms.

    The gap of each value is scaled by ``1 + |reference|``. A faithful
    continuation reproduces the released arms: exactly for the identifiability
    generator, and up to float32 round-off of the vectorised drift for the
    continuous one.

    Args:
        reb: A rebuilt episode.

    Returns:
        The largest scaled absolute gap over the continued rows and all
        variables of both arms, ``0.0`` when nothing is continued.

    Raises:
        ValueError: If the episode kind is not supported.
    """
    obs, intv = _continue(reb, _realized_noise(reb))
    rows = _continued_rows(reb)
    worst = 0.0
    for got, ref in ((obs[0], reb.x_obs_latent[rows]), (intv[0], reb.x_int_latent[rows])):
        if ref.numel():
            worst = max(worst, float(((got - ref).abs() / (1.0 + ref.abs())).max()))
    return worst


@torch.no_grad()
def oracle_effect(
    reb: RebuiltEpisode,
    n_draws: int = 256,
    generator: torch.Generator | None = None,
    chunk: int = 256,
) -> OracleEstimate:
    """Estimate the expected paired effect given the full state before the onset.

    Each draw continues both arms from the realised latent history with fresh
    noise shared by the two arms, and the estimate averages the paired effect
    at the query over the draws.

    Args:
        reb: A rebuilt episode.
        n_draws: Number of Monte Carlo draws, at least 2.
        generator: Torch RNG for the draws. Seed it per episode for
            reproducible estimates.
        chunk: Draws simulated per batch, which bounds the memory of the
            continuation. The noise of all draws is drawn first, so the
            estimate does not depend on ``chunk``.

    Returns:
        The estimate with its Monte Carlo standard error.

    Raises:
        ValueError: If ``n_draws`` is below 2, ``chunk`` is not positive, or
            fewer than 2 draws are finite.
    """
    if n_draws < 2 or chunk < 1:
        raise ValueError(f"need n_draws >= 2 and chunk >= 1, got {n_draws} and {chunk}")
    noise = _fresh_noise(reb, n_draws, generator)
    parts = []
    for lo in range(0, n_draws, chunk):
        hi = min(lo + chunk, n_draws)
        part = {v: n[lo:hi] for v, n in noise.items()} if isinstance(noise, dict) else noise[lo:hi]
        obs, intv = _continue(reb, part)
        if obs.shape[1] == 0:
            parts.append(torch.zeros(hi - lo, dtype=torch.float64))
            continue
        parts.append((intv[:, -1, reb.query_topo] - obs[:, -1, reb.query_topo]).double())
    effects = torch.cat(parts)
    keep = torch.isfinite(effects)
    kept = effects[keep]
    if kept.numel() < 2:
        raise ValueError(f"episode {reb.episode.scm_id}: fewer than 2 finite draws")
    std = float(kept.std(unbiased=True))
    return OracleEstimate(
        effect=float(kept.mean()),
        std=std,
        se=std / math.sqrt(kept.numel()),
        n_draws=int(kept.numel()),
        n_dropped=int((~keep).sum()),
    )

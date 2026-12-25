#!/usr/bin/env python
"""Validity audit of every released suite whose two arms share their noise.

The audits of the 2026-09 folder checked the suites in three different files
and left two gaps: the intervention value was read at the onset row only, and
nothing compared the hidden variables of a structure with the released
columns after version 1.1.0 of dot-Identifiability-v1. This script checks all
released files of the seven suites with shared noise in one pass, episode by
episode:

1. **Pre-onset agreement.** ``x_obs`` and ``x_int`` are equal before the first
   intervened row (``NaN`` equal to ``NaN``).
2. **Intervention value.** Under a hard intervention every target column of
   ``x_int`` holds the value at *every* step that the episode lists.
3. **Effect identity.** A stored ``y_causal_effect`` equals ``y_true`` minus the
   factual level at the query.
4. **Hidden variables.** A variable that the structure hides holds no value in
   either arm, or is not a column of the file at all.
5. **Zeroed arms.** Neither arm is all zero.

Checks 1, 3 and 5 are those of ``suite_invariants_2026_10.py``, which this
script imports, so both records mean the same thing. Before the audit, one
valid episode is corrupted once per check, and the check must notice it. Run
from the repository root::

    python results/reference/suite_audit_2026-12/scripts/suite_audit.py --workers 4
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import multiprocessing
import subprocess
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import torch

import dotime
from dotime.baselines import _canonical_summary_graph
from dotime.benchmarks import _SUITE_REGISTRY, Episode, load_benchmark

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "results/reference/audit_2026-09/scripts"))
from suite_invariants_2026_10 import invariants  # noqa: E402

# The two arms of dot-Generic-100k are independent draws, so none of the
# pairing checks applies to it.
SUITES = tuple(name for name in _SUITE_REGISTRY if name != "dot-Generic-100k")
# Releases store the value as float32, the specification as a Python float.
VALUE_TOL = 1e-5


def is_hard(episode: Episode) -> bool:
    """Whether the episode's intervention sets its targets to one value.

    Args:
        episode: A benchmark episode.

    Returns:
        ``True`` for a hard intervention.
    """
    return episode.intervention.intervention_type.value == "hard"


def value_at_every_step(episode: Episode) -> bool:
    """Whether a hard intervention holds its value at every step it lists.

    Args:
        episode: An episode with a hard intervention.

    Returns:
        ``True`` if every target column of ``x_int`` equals the value at every
        listed step.
    """
    spec = episode.intervention
    cells = episode.x_int[list(spec.times)][:, list(spec.targets)]
    return bool((cells - float(spec.values)).abs().max() < VALUE_TOL)


def hidden_columns(episode: Episode) -> tuple[list[str], list[str]]:
    """Hidden variables of an episode and the columns that its file should have.

    Three records say what is hidden. dot-Wide-v1 lists the removed nodes. A
    named structure hides what its definition hides, and most suites also
    store the graph of the episode. Where both exist they must agree, because
    a wrong label in the record would make the audit look at the wrong column.

    Args:
        episode: A benchmark episode.

    Returns:
        ``(hidden, columns)``: the names of the hidden variables and the names
        of the file's columns in order.

    Raises:
        ValueError: If the stored graph contradicts the structure, or the
            episode records neither.
    """
    latent = episode.metadata.get("latent")
    if latent is not None:
        return list(latent["hidden"]), list(latent["columns"])
    graph = episode.metadata.get("graph")
    # The graph record names its columns and lists the hidden ones by position.
    recorded = (
        None
        if graph is None
        else ([graph["columns"][i] for i in graph["hidden"]], list(graph["columns"]))
    )
    if episode.structure is None or episode.structure.startswith("regime_"):
        if recorded is None:
            raise ValueError(f"episode {episode.scm_id} records neither structure nor graph")
        return recorded
    names, _summary, hidden = _canonical_summary_graph(episode.structure)
    defined = ([n for n in names if n in hidden], list(names))
    if recorded is not None and (sorted(recorded[0]), recorded[1]) != (
        sorted(defined[0]),
        defined[1],
    ):
        raise ValueError(f"episode {episode.scm_id}: graph {recorded}, structure {defined}")
    return defined


def hidden_status(episode: Episode) -> str:
    """How an episode's file treats the variables that its structure hides.

    Args:
        episode: A benchmark episode.

    Returns:
        ``"none"`` if nothing is hidden, ``"absent"`` if no hidden variable is a
        column of either arm, ``"zero"`` if every hidden column is present and
        holds no non-zero value in either arm, and ``"exposed"`` otherwise. A
        file whose width does not match its record is ``"exposed"`` too.
    """
    hidden, columns = hidden_columns(episode)
    if not hidden:
        return "none"
    widths = {episode.x_obs.shape[1], episode.x_int.shape[1]}
    if widths != {len(columns)}:
        return "exposed"
    present = [columns.index(name) for name in hidden if name in columns]
    if not present:
        full = (episode.metadata.get("latent") or {}).get("n_vars_full")
        return "absent" if full == len(columns) + len(hidden) else "exposed"
    if len(present) != len(hidden):
        return "exposed"
    # A masked cell of an observed suite is NaN and shows nothing.
    arms = (torch.nan_to_num(arm[:, present]) for arm in (episode.x_obs, episode.x_int))
    return "zero" if all(not bool(torch.any(arm != 0)) for arm in arms) else "exposed"


def audit(episodes: Sequence[Episode]) -> dict[str, Any]:
    """Count the episodes of one suite that pass each check.

    Args:
        episodes: The episodes of one released suite.

    Returns:
        Counts per check. Every ``*_failed`` entry is zero for a valid suite.
    """
    base = invariants(episodes)
    n = len(episodes)
    n_hard = n_value = n_steps = 0
    status = dict.fromkeys(("none", "zero", "absent", "exposed"), 0)
    by_structure: dict[str, int] = {}
    for ep in episodes:
        if is_hard(ep):
            n_hard += 1
            n_value += value_at_every_step(ep)
            n_steps += len(ep.intervention.times)
        s = hidden_status(ep)
        status[s] += 1
        if s in ("zero", "absent"):
            key = str(ep.structure)
            by_structure[key] = by_structure.get(key, 0) + 1
    n_effect = base["episodes_with_effect_field"]
    effect_ok = round((base["effect_identity_frac_of_those"] or 0.0) * n_effect)
    return {
        "n_episodes": n,
        "pre_onset_failed": n - round(base["pre_onset_equal_frac"] * n),
        "zeroed_arm_failed": round(base["zeroed_frac"] * n),
        "hard_interventions": n_hard,
        "hard_steps_checked": n_steps,
        "value_failed": n_hard - n_value,
        "episodes_with_effect_field": n_effect,
        "effect_identity_failed": n_effect - effect_ok,
        "hidden": {
            "episodes_without_hidden": status["none"],
            "zero_in_both_arms": status["zero"],
            "absent_from_the_file": status["absent"],
            "exposed_failed": status["exposed"],
            "by_structure": dict(sorted(by_structure.items())),
        },
    }


def failures(result: dict[str, Any]) -> dict[str, int]:
    """The failing checks of one audit result.

    Args:
        result: Output of :func:`audit`.

    Returns:
        ``{check: number of failing episodes}``, empty for a valid suite.
    """
    flat = {**result, **result["hidden"]}
    return {k: v for k, v in flat.items() if k.endswith("_failed") and v}


def _clone(episode: Episode) -> Episode:
    """Copy an episode so that a test can corrupt it.

    Args:
        episode: The episode to copy.

    Returns:
        A copy that shares no tensor and no metadata with the input.
    """
    return dataclasses.replace(
        episode,
        x_obs=episode.x_obs.clone(),
        x_int=episode.x_int.clone(),
        y_true=episode.y_true.clone(),
        metadata=copy.deepcopy(episode.metadata),
    )


def _break_pre_onset(ep: Episode) -> None:
    """Change one value of the intervened arm before the onset."""
    ep.x_int[3, ep.query_target[0]] += 1.0


def _break_last_step(ep: Episode) -> None:
    """Change the treated column at the last listed step, away from the query."""
    ep.x_int[ep.intervention.times[-1], ep.intervention.targets[0]] += 1.0


def _break_effect(ep: Episode) -> None:
    """Store the level as the effect, which is the defect of version 1.0.0."""
    ep.metadata["y_causal_effect"] = ep.y_true.tolist()


def _expose_hidden(ep: Episode) -> None:
    """Write one value into a hidden column of both arms."""
    hidden, columns = hidden_columns(ep)
    ep.x_obs[5, columns.index(hidden[0])] = ep.x_int[5, columns.index(hidden[0])] = 0.5


def _zero_factual_arm(ep: Episode) -> None:
    """Store the factual arm as zeros, as an unflagged divergence would."""
    ep.x_obs[:] = 0.0


def _list_hidden_node(ep: Episode) -> None:
    """List a removed node among the columns of the file."""
    latent = ep.metadata["latent"]
    latent["columns"][0] = latent["hidden"][0]


# Corruptions per suite and the check that has to notice each of them.
CORRUPTIONS: dict[str, tuple[tuple[Callable[[Episode], None], str], ...]] = {
    "dot-Identifiability-v1": (
        (_break_pre_onset, "pre_onset_failed"),
        (_break_effect, "effect_identity_failed"),
        (_expose_hidden, "exposed_failed"),
        (_zero_factual_arm, "zeroed_arm_failed"),
    ),
    "dot-Wide-v1": (
        (_break_last_step, "value_failed"),
        (_list_hidden_node, "exposed_failed"),
    ),
}


def self_test(name: str, episodes: Sequence[Episode]) -> dict[str, list[str]]:
    """Check that every check fails on an episode that was corrupted for it.

    An audit that reports no failure is only informative if it can fail, so a
    valid episode with a hidden variable and a hard intervention is broken
    once per check and must be flagged by the check it was broken for.

    Args:
        name: Suite name. A suite without an entry in :data:`CORRUPTIONS` has
            no test of its own.
        episodes: The episodes of that suite.

    Returns:
        ``{corruption: failing checks}``.

    Raises:
        AssertionError: If the valid episode is flagged, or a corruption is
            missed.
    """
    out: dict[str, list[str]] = {}
    for corrupt, check in CORRUPTIONS.get(name, ()):
        source = next(
            ep
            for ep in episodes
            if is_hard(ep)
            and hidden_status(ep) in ("zero", "absent")
            and min(ep.intervention.times) > 5
            and float(ep.y_true[0]) != 0.0
            and (name != "dot-Wide-v1" or len(ep.intervention.times) > 2)
        )
        label = (corrupt.__doc__ or corrupt.__name__).rstrip(".")
        assert not failures(audit([source])), f"{name}: valid episode flagged"
        broken = _clone(source)
        corrupt(broken)
        flagged = sorted(failures(audit([broken])))
        # An all-zero arm also breaks the agreement and the effect. Every other
        # corruption touches one property and must trip exactly one check.
        expected = check in flagged and (len(flagged) == 1 or check == "zeroed_arm_failed")
        assert expected, f"{name}: {label}: expected {check}, got {flagged}"
        out[label] = flagged
    return out


def audit_suite(name: str) -> tuple[str, dict[str, Any]]:
    """Load the registered version of a suite, test the checks on it and audit it.

    Args:
        name: Suite name.

    Returns:
        ``(name, result)`` with the version and the self-test in the result.

    Raises:
        ValueError: If the loader returned generated stand-ins or an
            incomplete suite.
    """
    torch.set_num_threads(1)
    meta = _SUITE_REGISTRY[name]
    episodes = list(load_benchmark(name, version=meta.version))
    # Without files the loader generates a small stand-in, and auditing that
    # would say nothing about the release.
    if len(episodes) != meta.n_episodes or any(e.metadata.get("fallback") for e in episodes):
        raise ValueError(f"{name} {meta.version}: {len(episodes)} episodes, not the release")
    tested = self_test(name, episodes)
    return name, {"version": meta.version, "self_test": tested, **audit(episodes)}


def main() -> None:
    """Audit the suites in parallel and write the record.

    Raises:
        SystemExit: If any released episode fails a check.
        RuntimeError: If ``dotime`` is not imported from this checkout.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=HERE.parent / "suite_audit.json")
    args = ap.parse_args()
    if not Path(dotime.__file__).resolve().is_relative_to(ROOT / "src"):
        raise RuntimeError(f"dotime is imported from {dotime.__file__}, not from {ROOT / 'src'}")
    # Fork is not safe once torch has started threads, so the workers spawn.
    with ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn")) as pool:
        results = dict(pool.map(audit_suite, SUITES))
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    totals = {
        "suites": len(results),
        "corruptions_flagged": sum(len(r["self_test"]) for r in results.values()),
        "episodes": sum(r["n_episodes"] for r in results.values()),
        "hard_interventions": sum(r["hard_interventions"] for r in results.values()),
        "episodes_with_effect_field": sum(
            r["episodes_with_effect_field"] for r in results.values()
        ),
        "hidden_zero_in_both_arms": sum(r["hidden"]["zero_in_both_arms"] for r in results.values()),
        "hidden_absent_from_the_file": sum(
            r["hidden"]["absent_from_the_file"] for r in results.values()
        ),
        "failed": {n: f for n, r in results.items() if (f := failures(r))},
    }
    record = {
        "code_commit": commit,
        "dotime_version": dotime.__version__,
        "value_tolerance": VALUE_TOL,
        "totals": totals,
        "suites": results,
    }
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    for name, r in results.items():
        print(f"{name} {json.dumps(r)}")
    print(f"totals {json.dumps(totals)}")
    if totals["failed"]:
        raise SystemExit(f"failed checks: {totals['failed']}")


if __name__ == "__main__":
    main()

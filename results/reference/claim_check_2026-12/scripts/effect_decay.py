#!/usr/bin/env python
"""How does the effect in Figure 4 of the paper change with the offset from the onset?

``scripts/fig_effect_decay.py`` draws back-door systems of the continuous-time generator and
plots the mean absolute effect on the outcome by offset from the onset. This script draws
the same episodes and stores what the figure shows: the mean, its standard error and the
number of contributing episodes at every offset. A trajectory that ends before an offset
does not contribute to it, so the number of episodes falls with the offset.

The generator holds the treatment only inside a window, and the windows of the 800 systems
differ in length. The record therefore splits every mean into the episodes that still hold
the treatment at that offset and those that have released it. The split shows why the curve
of the figure falls.

The target statistics of both arms are logged and checked first. The script stops without
writing if its curve differs from that of the figure script. Run it from the repository
root with ``PYTHONPATH=src``. It takes less than a minute::

    python results/reference/claim_check_2026-12/scripts/effect_decay.py
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import numpy as np
import torch
from claim_check import OUT, check_targets, load_module

from dotime.continuous.extended_prior import ContinuousExtendedPrior

FIGURE_SCRIPT = OUT.parents[2] / "scripts" / "fig_effect_decay.py"
# The defaults of the figure script, with which the figure of the paper was drawn.
N_EPISODES, MAX_OFFSET, SEED0 = 800, 36, 20260719


def outcome_by_offset(
    n_episodes: int, max_offset: int, seed0: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draw the episodes of the figure and follow the outcome in both arms.

    The episodes, their order and their exclusions are those of ``effect_curve`` in the
    figure script, so the two curves must agree. This function keeps the levels as well,
    because the target check needs both arms and the figure script returns only the mean.

    Args:
        n_episodes: Number of episodes to draw, one seed each.
        max_offset: Number of offsets, starting at the onset itself.
        seed0: Seed of the first episode.

    Returns:
        Four arrays with one row per used episode and one column per offset: the factual
        level of the outcome, its level under the intervention, the absolute effect in
        units of the standard deviation of the factual outcome, and whether the treatment
        is still held at that offset. Where the trajectory ends before the offset, the
        first three are ``nan`` and the last is ``False``. The fifth array has one entry
        per used episode, the number of rows on which the treatment is held.

    Raises:
        AssertionError: If the two arms of an episode differ before the onset.
    """
    factual, intervened, effect, held, window_rows = [], [], [], [], []
    for seed in range(seed0, seed0 + n_episodes):
        torch.manual_seed(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            s = ContinuousExtendedPrior(tscm_structure="back_door", seed=seed).generate_sample()
        xo, xi = s["X_obs_full"], s["X_int"]
        onset, y = int(s["int_onset_idx"]), int(s["num_vars"]) - 1
        # Shared noise is what makes the difference of the arms an effect. The figure script
        # skips an episode without it, and here it is an error, so that no such skip is silent.
        assert torch.equal(xo[:onset], xi[:onset]), seed
        scale = float(xo[:, y].std())
        if scale < 1e-3:
            continue
        rows = [np.full(max_offset, np.nan) for _ in range(3)]
        steps = min(max_offset, xo.shape[0] - onset)
        rows[0][:steps] = xo[onset : onset + steps, y].numpy()
        rows[1][:steps] = xi[onset : onset + steps, y].numpy()
        # Same operations as the figure script, in single precision, so that the means agree.
        rows[2][:steps] = ((xi[:, y] - xo[:, y]).abs() / scale).numpy()[onset : onset + steps]
        for kept, row in zip((factual, intervened, effect), rows, strict=True):
            kept.append(row)
        # The treatment is held on the half-open window that ends at ``t_int_end``. From the
        # first row at or after that time the system runs free again.
        times, t_end = s["times"].numpy(), float(s["t_int_end"])
        still_held = np.zeros(max_offset, dtype=bool)
        still_held[:steps] = times[onset : onset + steps] < t_end
        held.append(still_held)
        window_rows.append(int(np.sum(times[onset:] < t_end)))
    return (
        np.array(factual),
        np.array(intervened),
        np.array(effect),
        np.array(held),
        np.array(window_rows),
    )


def mean_or_none(values: np.ndarray) -> float | None:
    """Mean of the values, or ``None`` if there is none.

    Args:
        values: Effects of the episodes of one group at one offset.

    Returns:
        Their mean. ``None`` stands for an empty group, because the record is strict JSON
        and cannot hold ``nan``.
    """
    return float(values.mean()) if values.size else None


def summarise(effect: np.ndarray, held: np.ndarray, window_rows: np.ndarray) -> dict[str, Any]:
    """Reduce the effects of all episodes to the curve of the figure.

    Args:
        effect: Absolute effect by episode and offset, ``nan`` after the end of a trajectory.
        held: Whether the treatment is still held, by episode and offset.
        window_rows: Number of rows on which each episode holds the treatment.

    Returns:
        The peak, the start of the decline, the length of the windows, the range of the mean
        while the treatment is held and after its release, and one entry per offset. An
        entry has the number of contributing episodes, the mean and its standard error, the
        number of episodes that still hold the treatment, and the mean of each of the two
        groups. The standard error divides the population standard deviation by the root of
        the number of episodes, as the band of the figure does. The decline is ``None`` if
        the curve has none, and the mean of an empty group is ``None``.
    """
    present = ~np.isnan(effect)
    n = np.sum(present, axis=0)
    mean = np.nanmean(effect, axis=0)
    se = np.nanstd(effect, axis=0) / np.sqrt(n)
    peak = int(np.argmax(mean))
    # The decline starts after the first offset from which every later mean is below every
    # earlier one. This needs no threshold, which a noisy plateau would make arbitrary.
    # Offset 0 is left out, because the outcome has not responded to the treatment yet.
    last = next(
        (k for k in range(peak, len(mean) - 1) if mean[1 : k + 1].min() > mean[k + 1 :].max()),
        None,
    )
    decline = None
    if last is not None:
        decline = {
            "last_offset_before": last,
            "lowest_mean_from_offset_1_to_it": float(mean[1 : last + 1].min()),
            "highest_mean_after_it": float(mean[last + 1 :].max()),
        }
    # The mean of the figure mixes episodes that still hold the treatment with episodes
    # that have released it. Only the split tells whether the curve falls because the
    # effect fades under a held treatment or because more and more windows have closed.
    n_held = np.sum(present & held, axis=0)
    mean_held = [mean_or_none(effect[present[:, k] & held[:, k], k]) for k in range(len(mean))]
    mean_released = [mean_or_none(effect[present[:, k] & ~held[:, k], k]) for k in range(len(mean))]
    # Offset 0 is left out again: the outcome has not responded yet, in either group.
    while_held = [m for m in mean_held[1:] if m is not None]
    after_release = [m for m in mean_released[1:] if m is not None]
    return {
        "peak": {"offset": peak, "mean": float(mean[peak])},
        "decline": decline,
        "window": {
            "rows_min": int(window_rows.min()),
            "rows_median": float(np.median(window_rows)),
            "rows_max": int(window_rows.max()),
            "share_held_at_last_offset": float(n_held[-1] / n[-1]),
            "lowest_mean_while_held_from_offset_1": min(while_held),
            "highest_mean_while_held_from_offset_1": max(while_held),
            "lowest_mean_after_release": min(after_release),
            "highest_mean_after_release": max(after_release),
        },
        "offsets": [
            {
                "offset": k,
                "n_episodes": int(n[k]),
                "mean": float(mean[k]),
                "se": float(se[k]),
                "n_held": int(n_held[k]),
                "mean_held": mean_held[k],
                "mean_released": mean_released[k],
            }
            for k in range(len(mean))
        ],
    }


def main() -> None:
    """Draw the episodes, check both arms and the figure's curve, and write the record.

    Raises:
        AssertionError: If an arm is degenerate, or if the curve differs from that of the
            figure script.
    """
    factual, intervened, effect, held, window_rows = outcome_by_offset(
        N_EPISODES, MAX_OFFSET, SEED0
    )
    scored = ~np.isnan(effect)
    targets = check_targets("effect by offset", factual[scored], intervened[scored])
    out: dict[str, Any] = {
        "exploratory": True,
        "figure_script": "scripts/fig_effect_decay.py",
        "structure": "back_door",
        "generator": "ContinuousExtendedPrior",
        "seed0": SEED0,
        "n_drawn": N_EPISODES,
        "n_used": len(effect),
        "unit": "standard deviation of the factual outcome over its trajectory",
        "targets": targets,
        **summarise(effect, held, window_rows),
    }
    _, mean, se, used = load_module(FIGURE_SCRIPT).effect_curve(N_EPISODES, MAX_OFFSET, SEED0)
    stored = out["offsets"]
    gap = max(
        float(np.abs(mean - [row["mean"] for row in stored]).max()),
        float(np.abs(se - [row["se"] for row in stored]).max()),
    )
    assert used == out["n_used"], (used, out["n_used"])
    assert gap < 1e-9, gap
    out["largest_difference_to_figure_script"] = gap
    (OUT / "effect_decay.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    peak, decline, window = out["peak"], out["decline"], out["window"]
    print(
        f"{out['n_used']} of {N_EPISODES} episodes, peak {peak['mean']:.3f} at offset "
        f"{peak['offset']}, decline after offset {decline and decline['last_offset_before']}, "
        f"{stored[-1]['n_episodes']} episodes at offset {stored[-1]['offset']}"
    )
    print(
        f"mean {window['lowest_mean_while_held_from_offset_1']:.3f} to "
        f"{window['highest_mean_while_held_from_offset_1']:.3f} while the treatment is held, "
        f"{window['lowest_mean_after_release']:.3f} to {window['highest_mean_after_release']:.3f} "
        f"after its release, {stored[-1]['n_held']} episodes still hold it at offset "
        f"{stored[-1]['offset']}"
    )


if __name__ == "__main__":
    main()

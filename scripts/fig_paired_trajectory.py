"""Figure: one episode under shared and under independent noise.

The paper's fig:traj. It shows the difference between the two kinds of ground
truth that DoTime releases:

* a *counterfactual* pair shares one noise realisation between the factual and
  the intervened arm, so the arms are identical before the onset and their
  difference afterwards is the effect of this episode;
* an *interventional* pair draws fresh noise for the intervened arm, so the arms
  differ everywhere and only their distributions can be compared.

Both pairs come from the continuous-time generator with the same seed. The seed
fixes the SCM, the factual arm and the intervention, and ``pair_mode`` alone
decides which noise the intervened arm gets. The script ASSERTS that the two
calls agree on everything else and that the shared-noise arms are bit-identical
before the onset. An earlier PDF of this figure showed arms that differed before
the onset under a caption that claimed shared noise, which is why these checks
are part of the script and not of a review.

Style follows do-over-time-pfn's presentation figures (factual blue, intervened
dashed, onset marked, window shaded).

    python scripts/fig_paired_trajectory.py --out fig_trajectory.pdf
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from dotime.continuous.extended_prior import ContinuousExtendedPrior

# ACM production accepts Type 1 and TrueType fonts only. Matplotlib's default PDF
# backend embeds Type 3 glyphs, so the fonts are embedded as TrueType (type 42).
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

COL_OBS = "#1f77b4"
COL_CF = "#d62728"
# Orange and not green: red and green are the pair that the most common colour
# vision deficiency confuses, and the two intervened arms must stay apart.
COL_INT = "#e08214"


def sample(seed: int, pair_mode: str) -> dict:
    """Draw one back-door episode of the continuous-time generator.

    Args:
        seed: Seed of the prior. It fixes the SCM, the factual arm and the intervention.
        pair_mode: ``"counterfactual"`` reuses the factual noise for the intervened arm,
            ``"interventional"`` draws fresh noise for it.

    Returns:
        The sample dictionary of ``ContinuousExtendedPrior.generate_sample``.
    """
    torch.manual_seed(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        prior = ContinuousExtendedPrior(tscm_structure="back_door", seed=seed, pair_mode=pair_mode)
        return prior.generate_sample()


def pick_episode(seed0: int, tries: int = 100):
    """First seed giving a mid-trajectory window with a clearly visible effect.

    Deterministic given seed0: seeds are scanned in order and the first
    acceptable one wins, so the figure regenerates identically.

    Args:
        seed0: First seed to try.
        tries: Number of consecutive seeds to scan.

    Returns:
        The seed, the factual arm, the shared-noise arm, the onset index, the last index
        of the window, the treated variable, the queried variable and the intervention
        value.

    Raises:
        SystemExit: If no seed in the range gives a suitable episode.
        AssertionError: If the shared-noise arms differ before the onset.
    """
    for i in range(tries):
        seed = seed0 + i
        s = sample(seed, "counterfactual")
        xo, xi = s["X_obs_full"], s["X_int"]
        onset = int(s["int_onset_idx"])
        t_len = xo.shape[0]
        n = int(s["num_vars"])
        # t_int_end is the absolute time; the regular schedule has dt=1.
        end = min(round(float(s["t_int_end"])), t_len - 1)
        if onset < 45 or end > t_len - 30 or end - onset < 12:
            continue
        y, a = int(s["query_target"]), int(s["intervention_target"])
        if y == a:
            continue  # the "effect" would just be the clamp itself
        eff = float((xo[onset:, y] - xi[onset:, y]).abs().max())
        if eff < 1.2 * float(xo[:onset, y].std()):
            continue
        # the property this figure exists to show -- and the reason it is drawn
        # from the continuous generator: the arms share one noise realisation.
        assert torch.equal(xo[:onset], xi[:onset]), "arms differ pre-onset"
        assert n > max(y, a)
        return seed, xo, xi, onset, end, a, y, float(s["intervention_value"])
    raise SystemExit(f"no suitable episode in {tries} seeds from {seed0}")


def independent_arm(
    seed: int, xo: torch.Tensor, onset: int, a: int, y: int, value: float
) -> torch.Tensor:
    """Draw the intervened arm of the same episode with fresh noise.

    Args:
        seed: Seed of the episode that ``pick_episode`` chose.
        xo: Factual arm of that episode.
        onset: Onset index of that episode.
        a: Treated variable of that episode.
        y: Queried variable of that episode.
        value: Intervention value of that episode.

    Returns:
        The intervened arm under independent noise.

    Raises:
        AssertionError: If the second call does not reproduce the SCM, the factual arm
            and the intervention of the first, or if its arm equals the factual arm
            before the onset. Either would mean the two panels compare different
            episodes, or that the noise is not independent after all.
    """
    s = sample(seed, "interventional")
    assert torch.equal(s["X_obs_full"], xo), "the factual arm changed with pair_mode"
    assert int(s["int_onset_idx"]) == onset, "the onset changed with pair_mode"
    assert int(s["intervention_target"]) == a, "the treated variable changed with pair_mode"
    assert int(s["query_target"]) == y, "the queried variable changed with pair_mode"
    assert float(s["intervention_value"]) == value, "the intervention value changed with pair_mode"
    xi = s["X_int"]
    assert not torch.equal(xo[:onset], xi[:onset]), (
        "independent-noise arm equals the factual arm pre-onset"
    )
    return xi


def main(argv: list[str] | None = None) -> int:
    """Pick the episode, draw both intervened arms and write the figure.

    Args:
        argv: Command-line arguments, or ``None`` for ``sys.argv``.

    Returns:
        Process exit status, zero on success.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed0", type=int, default=20260719)
    ap.add_argument("--out", type=Path, default=Path("fig_trajectory.pdf"))
    args = ap.parse_args(argv)

    seed, xo, x_cf, onset, end, a, y, val = pick_episode(args.seed0)
    x_int = independent_arm(seed, xo, onset, a, y, val)
    lo = max(0, onset - 45)
    hi = min(xo.shape[0], end + 40)
    ts = list(range(lo, hi))
    dashed = (0, (3, 1.2))
    dashdot = (0, (4, 1.2, 1, 1.2))

    fig, (ax_a, ax_cf, ax_int) = plt.subplots(
        3, 1, figsize=(3.4, 3.75), sharex=True, height_ratios=[0.8, 1.25, 1.25]
    )

    # The independent-noise treatment goes underneath and thin: outside the window it is
    # just another noisy path, and three equal lines would hide the clamp.
    ax_a.plot(ts, x_int[lo:hi, a], color=COL_INT, lw=0.8, alpha=0.75, ls=dashdot)
    ax_a.plot(ts, xo[lo:hi, a], color=COL_OBS, lw=1.3, alpha=0.85)
    ax_a.plot(ts, x_cf[lo:hi, a], color=COL_CF, lw=1.5, ls=dashed)
    ax_a.set_ylabel("Treatment $A$", fontsize=8)
    a_low, a_high = ax_a.get_ylim()
    ax_a.set_ylim(a_low, a_high + 0.30 * (a_high - a_low))  # room for the label of the clamp

    # One outcome panel per kind of pair. The filled gap is what each pair measures:
    # zero before the onset under shared noise, nonzero everywhere under independent noise.
    for ax, arm, colour, style, label in (
        (ax_cf, x_cf, COL_CF, dashed, "Counterfactual, shared noise"),
        (ax_int, x_int, COL_INT, dashdot, "Interventional, independent noise"),
    ):
        ax.fill_between(ts, xo[lo:hi, y], arm[lo:hi, y], color=colour, alpha=0.16, lw=0)
        ax.plot(ts, xo[lo:hi, y], color=COL_OBS, lw=1.3, alpha=0.85, label="Factual")
        ax.plot(ts, arm[lo:hi, y], color=colour, lw=1.5, ls=style, label=label)
        ax.set_ylabel("Outcome $Y$", fontsize=8)
        ax.legend(
            loc="upper left", fontsize=6.5, frameon=False, handlelength=2.2, borderaxespad=0.2
        )
    # Same scale in both outcome panels, so that the two gaps can be compared by eye.
    low = min(ax_cf.get_ylim()[0], ax_int.get_ylim()[0])
    high = max(ax_cf.get_ylim()[1], ax_int.get_ylim()[1])
    span = high - low
    for ax in (ax_cf, ax_int):
        ax.set_ylim(low, high + 0.40 * span)  # headroom for the legend
    ax_int.set_xlabel("Time $t$", fontsize=8)

    for ax in (ax_a, ax_cf, ax_int):
        ax.axvspan(onset, end, color="0.5", alpha=0.10, lw=0)
        ax.axvline(onset, color="0.4", ls="--", lw=0.9)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=7)
    # The gap to the frame is given in points. A label placed at the upper axis limit touches
    # the frame line, and a gap in data units would change with the scale of the episode.
    ax_a.annotate(
        "do$(A{=}v)$",
        xy=((onset + end) / 2, 1.0),
        xycoords=ax_a.get_xaxis_transform(),
        xytext=(0, -3),
        textcoords="offset points",
        fontsize=7,
        color="0.3",
        va="top",
        ha="center",
    )

    fig.align_ylabels()
    fig.tight_layout(h_pad=0.4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    pre_cf = float((xo[:onset, y] - x_cf[:onset, y]).abs().max())
    pre_int = float((xo[:onset, y] - x_int[:onset, y]).abs().max())
    print(
        f"wrote {args.out}  (seed {seed}, onset {onset}, window {onset}-{end}, A=var {a}, Y=var {y}, v={val:.2f}; "
        f"largest pre-onset gap in Y: shared noise {pre_cf:.3g}, independent noise {pre_int:.3g})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

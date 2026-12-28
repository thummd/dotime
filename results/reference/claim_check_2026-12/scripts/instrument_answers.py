#!/usr/bin/env python
"""How does the instrument estimator score on the episodes where it gives an answer?

``IV2SLS`` returns the mean before the onset when its first stage explains less than 10% of
the variance of the treatment. Its contrast is then exactly zero, and the contrast sign
counts a zero as a wrong answer. On ``instrumental_variable`` of ``dot-Identifiability-v1``
1.2.0 this happens in two thirds of the episodes, so the pooled score of the estimator says
little about its estimates. This script scores ``IV2SLS`` and the unadjusted regression
``NaiveOLS`` on the episodes where ``IV2SLS`` answers, with paired intervals.

It reads the per-episode predictions of the detection-power study and predicts nothing
again. The sign rules, the scoring threshold and the bootstrap are those of the study and of
the record of the contrast sign, whose functions it calls. It first reproduces the stored
share of abstentions, the stored number of answers on scored episodes and the stored
accuracies, and it stops without writing if one differs. The target statistics of both arms
are logged and checked before any score.

Exploratory: no prediction was registered, and the estimator itself selects the episodes
with an answer. Run it from the repository root with ``PYTHONPATH=src``. It takes a few
seconds::

    python results/reference/claim_check_2026-12/scripts/instrument_answers.py
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from claim_check import OUT, REFERENCE, STUDY, check_targets, load_module

# The functions of the two records are called and not copied, so that a validity mask or a
# bootstrap seed cannot drift from the published numbers that this record is read against.
CONTRAST = REFERENCE / "contrast_sign_2026-12"
contrast_sign = load_module(CONTRAST / "scripts" / "contrast_sign.py")

STRUCTURE = "instrumental_variable"
INSTRUMENT = "IV2SLS"
UNADJUSTED = "NaiveOLS"
Cells = dict[str, dict[str, np.ndarray]]


def restrict(cells: Cells, keep: np.ndarray) -> Cells:
    """Keep some episodes of both estimators.

    Args:
        cells: Columns by estimator, aligned by episode.
        keep: Boolean mask over the episodes.

    Returns:
        The columns of :data:`INSTRUMENT` and :data:`UNADJUSTED` on the kept episodes.
    """
    return {e: {c: v[keep] for c, v in cells[e].items()} for e in (INSTRUMENT, UNADJUSTED)}


def named(difference: dict[str, Any]) -> dict[str, Any]:
    """Label the two values of a paired difference by their estimators.

    Args:
        difference: Output of ``difference`` or ``rmse_difference`` of the record of the
            contrast sign, with the instrument estimator first.

    Returns:
        The number of episodes, the value of each estimator under its name, the difference
        of the instrument estimator to the unadjusted regression and its 95% interval.
    """
    count = {k: v for k, v in difference.items() if k in ("n", "n_scored")}
    return {
        **count,
        INSTRUMENT: difference["a"],
        UNADJUSTED: difference["b"],
        "diff": difference["diff"],
        "ci95": difference["ci95"],
    }


def compare(cells: Cells) -> dict[str, Any]:
    """Score both estimators on one group of episodes, with paired differences.

    Args:
        cells: Output of :func:`restrict`.

    Returns:
        The number of episodes, the contrast-sign and the effect-sign accuracy on the scored
        ones with the number of episodes where only one estimator finds the sign, and the
        effect RMSE on all of them.

    Raises:
        AssertionError: If the difference of two accuracies is not the difference of these
            two numbers of episodes over the scored ones.
    """
    out: dict[str, Any] = {"n_episodes": int(cells[INSTRUMENT]["pred"].size)}
    for score in ("contrast", "effect"):
        ok = contrast_sign.correct(cells, score)
        first, second = ok[INSTRUMENT], ok[UNADJUSTED]
        paired = named(contrast_sign.difference(first, second))
        # The ends of a percentile interval move with the seed by one episode. The two
        # counts state the paired difference without any resampling.
        only = {
            INSTRUMENT: int((first & ~second).sum()),
            UNADJUSTED: int((~first & second).sum()),
        }
        assert np.isclose(
            (only[INSTRUMENT] - only[UNADJUSTED]) / paired["n_scored"],
            paired["diff"],
            rtol=0,
            atol=1e-12,
        ), score
        out[f"{score}_sign"] = {**paired, "episodes_where_only_one_finds_the_sign": only}
    out["effect_rmse"] = named(contrast_sign.rmse_difference(cells, INSTRUMENT, UNADJUSTED))
    return out


def reproduce(cells: Cells, answers: np.ndarray, groups: dict[str, Any]) -> int:
    """Assert that the script reproduces what two records already store.

    Args:
        cells: The columns of every estimator on the whole structure.
        answers: Mask of the episodes where the instrument estimator answers.
        groups: The scores with and without an answer, from :func:`compare`.

    Returns:
        The number of stored values that were compared.

    Raises:
        AssertionError: If one of them differs.
    """
    c = cells[INSTRUMENT]
    ours = contrast_sign.cell_metrics(c["pred"], c["pred_ref"], c["y_true"], c["y_obs"])
    study = json.loads((STUDY / "ident_v1_2.json").read_text())
    stored = study["estimators"][INSTRUMENT]["per_structure"][STRUCTURE]
    record = json.loads((CONTRAST / "contrast_sign.json").read_text())["structures"][STRUCTURE]
    with_answer, without = (groups[g]["contrast_sign"] for g in ("answers", "no_answer"))
    n_scored = with_answer["n_scored"] + without["n_scored"]
    pooled = contrast_sign.correct(cells, "contrast")
    keys = ("v_invariant_frac", "contrast_n_calls", "contrast_sign_acc_calls", "effect_rmse")
    checks = [(ours[key], stored[key]) for key in keys]
    checks += [
        (float((~answers).mean()), stored["v_invariant_frac"]),
        (with_answer["n_scored"], stored["contrast_n_calls"]),
        (n_scored, record["n_scored"]),
        (without["n_scored"] / n_scored, record["accuracy"][INSTRUMENT]["zero_contrast_frac"]),
    ]
    for name in (INSTRUMENT, UNADJUSTED):
        accuracy = float(pooled[name].mean())
        checks.append((accuracy, record["accuracy"][name]["contrast_sign"]))
        # The two groups split the scored episodes, so their accuracies must average to the
        # pooled one. This ties the new numbers to the published score of each estimator.
        parts = sum(
            groups[g]["contrast_sign"][name] * groups[g]["contrast_sign"]["n_scored"]
            for g in groups
        )
        assert np.isclose(parts / n_scored, accuracy, rtol=0, atol=1e-12), name
    for ours_value, stored_value in checks:
        assert ours_value == stored_value, (ours_value, stored_value)
    # The study stores this accuracy after a pass through float32.
    assert np.isclose(with_answer[INSTRUMENT], stored["contrast_sign_acc_calls"], rtol=0, atol=1e-6)
    return len(checks) + 1


def main() -> None:
    """Score the two groups and write ``instrument_answers.json``.

    Raises:
        AssertionError: If a stored value is not reproduced or a target arm is degenerate.
    """
    cells = contrast_sign.load(STUDY / "ident_v1_2_predictions.parquet")[STRUCTURE]
    base = cells[UNADJUSTED]
    targets = {"all_episodes": check_targets(STRUCTURE, base["y_obs"], base["y_true"])}
    # The estimator returns the same level at both treatment values when its guard fails.
    answers = cells[INSTRUMENT]["pred"] != cells[INSTRUMENT]["pred_ref"]
    groups = {}
    for name, keep in (("answers", answers), ("no_answer", ~answers)):
        group = restrict(cells, keep)
        targets[name] = check_targets(name, group[UNADJUSTED]["y_obs"], group[UNADJUSTED]["y_true"])
        groups[name] = compare(group)
    n_scored = sum(g["contrast_sign"]["n_scored"] for g in groups.values())
    out = {
        "exploratory": True,
        "source": "../detection_power_2026-10/ident_v1_2_predictions.parquet",
        "structure": STRUCTURE,
        "bootstrap": {
            "seed": contrast_sign.BOOT_SEED,
            "n_boot": contrast_sign.N_BOOT,
            "unit": "episode of the group, paired between the two estimators",
            "interval": "2.5% and 97.5% quantiles of the resampled differences",
        },
        "targets": targets,
        "n_episodes": int(answers.size),
        "n_scored": n_scored,
        "share_without_answer": {
            "all_episodes": float((~answers).mean()),
            "scored_episodes": groups["no_answer"]["contrast_sign"]["n_scored"] / n_scored,
        },
        **groups,
        "stored_values_reproduced": reproduce(cells, answers, groups),
    }
    (OUT / "instrument_answers.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    for name, group in groups.items():
        for score in ("contrast_sign", "effect_sign", "effect_rmse"):
            d = group[score]
            print(
                f"{name:10s} {score:13s} n={d.get('n_scored', d.get('n')):4d} "
                f"{INSTRUMENT} {d[INSTRUMENT]:.3f} {UNADJUSTED} {d[UNADJUSTED]:.3f} "
                f"diff {d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
            )
    print("share without answer", json.dumps(out["share_without_answer"]))


if __name__ == "__main__":
    main()

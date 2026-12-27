# Validity audit of the seven suites with shared noise (December 2026)

A valid counterfactual pair of arms must pass three checks. The arms agree before the onset, the
intervention value sits in the treatment column, and the stored effect is the difference of the
two levels at the query. The checks are necessary and not sufficient: an audit of the files cannot
see an error that the files do not record. The audits of September and October ran these checks
on three files and left two gaps. They
read the intervention value at the onset row only, and they compared hidden variables with the
released columns for `dot-Identifiability-v1` 1.0.0 and 1.1.0 only. This audit checks every episode
of the current version of all seven suites in one pass, hidden variables included.

`dot-Generic-100k` is not in the audit. Its two arms are independent draws, so none of the pairing
checks applies to it.

## Result

No episode fails a check.

| Suite | Version | Episodes | Hard interventions | Steps checked | Effect field | Hidden variables |
|---|---|---|---|---|---|---|
| `dot-Identifiability-v1` | 1.2.0 | 12,150 | 12,150 | 12,150 | 12,150 | Zero in both arms, 5,400 episodes |
| `dot-SeasonalTrend-v1` | 1.0.0 | 10,000 | 10,000 | 10,000 | 10,000 | Zero in both arms, 4,000 |
| `dot-Observed-v1` | 1.0.0 | 10,800 | 10,800 | 10,800 | 10,800 | Zero in both arms, 4,800 |
| `dot-Continuous-v1` | 1.0.0 | 9,999 | 9,999 | 9,999 | 9,999 | Zero in both arms, 6,666 |
| `dot-ContinuousIrregular-v1` | 1.0.0 | 9,999 | 9,999 | 9,999 | 9,999 | Zero in both arms, 6,666 |
| `dot-Wide-v1` | 1.0.0 | 10,000 | 5,039 | 501,598 | None | Not in the file, 8,516 |
| `dot-RegimeSwitch-v1` | 1.1.0 | 9,999 | 4,952 | 497,870 | None | None recorded, see below |
| All | | 72,947 | 62,939 | | 52,948 | 27,532 zero, 8,516 absent |

Reading the columns:

- **Steps checked** counts the listed steps of the hard interventions. Both continuous-time suites
  list only the onset step of their window, so the audit reads the value there.
- **Effect field.** `dot-Wide-v1` and `dot-RegimeSwitch-v1` store no `y_causal_effect`. Their effect
  is `y_true` minus the factual level at the query (`dotime.evaluation.query_obs_levels`).
- **Hidden variables.** A named structure hides what its definition hides, and the audit requires
  that the graph stored with the episode says the same. The statement is about the value columns.
  The metadata of an episode may still name a hidden variable, for example the driver of
  `dot-SeasonalTrend-v1`.
- **`dot-RegimeSwitch-v1` records no hidden variable.** *Corrected on 2026-12-26.* The table said
  that the prior has none. The prior does mark nodes of each regime graph as hidden, with a
  probability of up to 30%. The builder of the regime-switching systems then renames every node and
  loses the marks (`regime_switching_builder.py`), so the suite releases those nodes as ordinary
  columns. The audit compares the files with the recorded variables only and cannot see this. The
  counts are unchanged. `../claim_check_2026-12/` names the columns (Section 6 of its README).

An audit without a failure is only informative if it can fail. Before the counts, the script
corrupts one valid episode once per check, and the check must notice it. The six corruptions and the
checks that flagged them are in the record (`self_test`).

## Files

| File | Contents |
|---|---|
| `scripts/suite_audit.py` | The checks. The pairing checks are imported from `../audit_2026-09/scripts/suite_invariants_2026_10.py` |
| `suite_audit.json` | Counts per suite, the self-test and the commit of the code |

```bash
PYTHONPATH=src python results/reference/suite_audit_2026-12/scripts/suite_audit.py --workers 4
```

The run takes about a minute and reads the suites from the cache of `dotime.benchmarks`.

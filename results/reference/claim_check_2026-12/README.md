# Fifteen statements checked against stored results (December 2026)

A check of the paper against this repository found twelve statements that no record held on its
own. A second check on 28 December 2026 added three, in Sections 13 to 15, and a count to
Section 6. This folder recomputes them. Sections 7 and 12 simulate trajectories, and Sections 10
and 11 read the archive. No model is trained or asked for a new prediction.

| File | Contents |
|---|---|
| `scripts/claim_check.py` | Sections 1 to 4, from files of this repository. It first reproduces the stored value next to each new one |
| `claim_check.json` | Its output |
| `scripts/query_rule.py` | Section 5, from the released files of two suites |
| `query_rule.json` | Its output |
| `scripts/regime_hidden_nodes.py` | Section 6, from the seeds and the released graphs of `dot-RegimeSwitch-v1` |
| `regime_hidden_nodes.json` | Its counts, for every column and for the queried one |
| `dot-RegimeSwitch-v1-<version>_hidden_nodes.jsonl.gz` | The hidden columns of every episode, one line per episode |
| `scripts/effect_decay.py` | Section 7, from the 800 systems that the script of Figure 4 draws |
| `effect_decay.json` | Its curve, with the number of episodes at every offset, split by whether the treatment is still held |
| `scripts/transfer_contrast.py` | Section 8, from the stored predictions of run D in `../review_runs_2026-12/` |
| `transfer_contrast.json` | The size of the contrast on all queries and on the scored ones, by checkpoint |
| `../../../scripts/adjustment_set_audit.py` | Section 9, the audit of the adjustment sets by d-separation. It stays with the scripts of the repository, where a test loads it |
| `adjustment_sets.json` | Its verdicts. A back-door set or a front-door regression that fails comes with one path that it leaves open |
| `scripts/zenodo_records.py` | Section 10, from the public interface of Zenodo |
| `zenodo_records.json` | The digital object identifier (DOI) of every released version, the concept DOI, the files, the other records under each concept DOI and the day of the request |
| `scripts/croissant_check.py` | Section 11, from the Croissant file of every registered Zenodo record and from the Hugging Face Hub |
| `croissant_check.json` | The properties that each file has and lacks, what the library `mlcroissant` reports, and the same for the descriptions that the mirror generates |
| `../../../scripts/fingerprint_frozen_suites.py` | Section 12, with the options `--full --versions all` |
| `laptop_regeneration.json` | Every regenerated episode compared with its release, the seconds per version and the machine |
| `scripts/window_runs.py` | Section 13, from the released files of the two continuous-time suites |
| `window_runs.json` | The rows that hold the treatment at its value in every episode, against the window that the prior states |
| `scripts/instrument_answers.py` | Section 14, from the stored predictions of `../detection_power_2026-10/` |
| `instrument_answers.json` | The scores of `IV2SLS` and `NaiveOLS` where the instrument estimator answers and where it does not, with paired intervals |
| `scripts/false_effect_strata.py` | Section 15, from the same predictions |
| `false_effect_strata.json` | The false-effect rate on the two null-effect structures by the distance of the intervention value and by the length of the history |

**Exploratory.** No prediction was registered for these checks. The third script takes about a
minute with eight workers. The command of Section 12, the one with `--full`, takes more than an
hour, and that section gives its time. Each of the others takes less than a minute:

```bash
PYTHONPATH=src python results/reference/claim_check_2026-12/scripts/claim_check.py
PYTHONPATH=src python results/reference/claim_check_2026-12/scripts/query_rule.py
PYTHONPATH=src python results/reference/claim_check_2026-12/scripts/regime_hidden_nodes.py --workers 8
PYTHONPATH=src python results/reference/claim_check_2026-12/scripts/effect_decay.py
PYTHONPATH=src python results/reference/claim_check_2026-12/scripts/transfer_contrast.py
PYTHONPATH=src python scripts/adjustment_set_audit.py
PYTHONPATH=src python results/reference/claim_check_2026-12/scripts/zenodo_records.py
python results/reference/claim_check_2026-12/scripts/croissant_check.py
OMP_NUM_THREADS=1 PYTHONPATH=src nice python scripts/fingerprint_frozen_suites.py --full \
    --versions all --workers 8 --out results/reference/claim_check_2026-12/laptop_regeneration.json
PYTHONPATH=src python results/reference/claim_check_2026-12/scripts/window_runs.py
PYTHONPATH=src python results/reference/claim_check_2026-12/scripts/instrument_answers.py
PYTHONPATH=src python results/reference/claim_check_2026-12/scripts/false_effect_strata.py
```

The two scripts of Sections 10 and 11 need network access. `croissant_check.py` runs after
`zenodo_records.py`, whose record it reads. It also needs a cached copy of every released
version, `pyarrow` and `mlcroissant`, which is no dependency of the package. The command of
Section 12 regenerates every released episode from its configuration and its seeds and compares
it with the cached copy.

## 1. The registered tests by trained structure

The three registered tests of the Do-Over-Time PFN score six structures. The models train on
three of them, `back_door`, `front_door` and `instrumental_variable`. The gain of the two later
tests comes mostly from these three.

| Test | Structures | Scored | Value visible | Value withheld | Difference in points |
|---|---|---|---|---|---|
| Re-test (`prereg_2026-09`) | All six | 3,528 | 0.538 | 0.544 | -0.7 [-1.2, -0.1] |
| | Trained | 1,997 | 0.540 | 0.544 | -0.4 [-1.5, +0.7] |
| | Not trained | 1,531 | 0.535 | 0.545 | -1.0 [-2.0, +0.0] |
| First later test (`prereg_2026-11`) | All six | 3,528 | 0.653 | 0.526 | +12.6 [+10.3, +15.0] |
| | Trained | 1,997 | 0.731 | 0.524 | +20.6 [+18.7, +22.5] |
| | Not trained | 1,531 | 0.551 | 0.529 | +2.2 [-3.9, +8.3] |
| Second later test (`prereg_2026-10_s15`) | All six | 3,528 | 0.662 | 0.527 | +13.5 [+12.0, +15.1] |
| | Trained | 1,997 | 0.747 | 0.529 | +21.8 [+19.9, +23.7] |
| | Not trained | 1,531 | 0.551 | 0.524 | +2.7 [-0.2, +5.6] |

The accuracies are means over three seeds. The interval runs between the outer ends of the
seed interval and the episode bootstrap, as in the registered labels. The registered analyses
store the rows for all six and for the trained structures. The rows for the other three are new.

## 2. The interval of prediction P5

P5 of `detection_power_2026-10` says that an unobserved confounder costs `NaiveOLS` accuracy.
`NaiveOLS` finds the sign of 718 of 846 effects on `bi_variate` and of 674 of 828 on
`bow_graph`, a loss of 3.5 points.

| Interval | Lower end | Upper end |
|---|---|---|
| Registered, 2,000 resamples and one fixed seed | +0.10 | 7.06 |
| 400,000 resamples | -0.12 | 7.06 |
| Wald | -0.12 | 7.05 |

The registered rule asks for an interval above zero, and the registered seed gives one. Only
17% of 2,000 other seeds do. P5 stays confirmed under its rule, but the lower end is zero within
the error of the bootstrap. Read the loss as 3.5 points with an interval from about 0 to 7.1.

## 3. Where `do-SVAR` abstains

`do-SVAR` returns the mean before the onset when the history is too short for its regression.
It does so in 1,747 of 12,150 episodes, all with an onset at step 50 or earlier. Its contrast is
then zero. The table gives the RMSE of the effect.

| Estimator | All episodes | `do-SVAR` fits | `do-SVAR` abstains |
|---|---|---|---|
| `do-SVAR` | 0.400 | 0.391 | 0.449 |
| `GraphRouter` | 0.434 | 0.376 | 0.685 |
| `NaiveOLS` | 0.421 | 0.376 | 0.624 |
| `NaiveOLS` with the same abstentions | 0.387 | 0.376 | 0.449 |
| Effect of zero | 0.492 | 0.499 | 0.449 |

The lowest pooled error of `do-SVAR` therefore comes from its abstentions. Where it fits its
model, the unadjusted regression has the lower error. On short histories an estimate of zero is
better than an unstable regression.

## 4. The size of the surviving graphs

`audit_2026-09/half_diverged_scaling.json` stores 1,000 generic episodes at `N_max = 60` and
`K_max = 8`. An arm diverges in 657 of them at the first attempt and in 187 after three retries.

| Episodes | Count | Median number of variables |
|---|---|---|
| First attempt | 1,000 | 28 |
| Last attempt | 1,000 | 13 |
| Survivors, last attempt without a diverged arm | 813 | 8 |

The stored `N_median` of 13 covers all 1,000 last attempts, the diverged ones included. The
survivors are smaller still. Retries therefore select small graphs.

The table follows the retry rule of the package, which redraws while either arm has diverged.
Before 0.2.0 the package redrew only while both arms had diverged. Under that rule 806 episodes
survive, with a median of 9 variables.

## 5. The query of the two larger suites

`dot-Wide-v1` and `dot-RegimeSwitch-v1` 1.1.0 query the untreated variable that the intervention
moves most at the last step of its window. Every episode of the released files follows this rule.
The rule raises the share of queries with an absolute effect of at least 0.1.

| Suite | Episodes | Follow the rule | Queried variable | Average untreated variable |
|---|---|---|---|---|
| `dot-Wide-v1` 1.0.0 | 10,000 | 10,000 | 89.3% | 35.6% |
| `dot-RegimeSwitch-v1` 1.1.0 | 9,999 | 9,999 | 78.8% | 46.1% |

A score on these suites describes strongly affected variables and not a random one. In 625
episodes of `dot-RegimeSwitch-v1` only one variable is untreated, so there is no choice.

## 6. The hidden nodes of `dot-RegimeSwitch-v1`

The prior gives every regime its own graph and hides each node with a probability of up to 30%.
The builder of the regime-switching systems renames all nodes and loses the marks. The suite
therefore releases the hidden nodes as ordinary columns. The script samples the graphs of every
episode again from its seed and reads the marks before they are lost.

| Version | Episodes | With a hidden node | With an untreated one | With an untreated one in a visited regime |
|---|---|---|---|---|
| 1.0.0 | 9,999 | 8,887 (88.9%) | 8,029 (80.3%) | Not recorded |
| 1.1.0 | 9,999 | 8,889 (88.9%) | 8,033 (80.3%) | 7,554 (75.5%) |

A node can be hidden in one regime and not in another. The two files with the hidden columns
therefore list them regime by regime. In the line `{"idx":0,"hidden_by_regime":[[2,4],[]]}`
columns 2 and 4 of episode 0 are hidden in the first regime, and none is hidden in the second.
A study of hidden variables should mask these columns or leave the suite out.

**The queried variable.** A score on the suite reads the queried variable, so a mark on it
matters more than a mark on another column. Neither version queries a treated variable. The
table counts the episodes whose queried variable the prior marks as hidden.

| Version | Episodes | Marked in some regime | In a visited regime | In the regime of the query step | In every visited regime |
|---|---|---|---|---|---|
| 1.0.0 | 9,999 | 4,103 (41.0%) | Not recorded | Not recorded | Not recorded |
| 1.1.0 | 9,999 | 3,781 (37.8%) | 3,430 (34.3%) | 1,358 (13.6%) | 258 (2.6%) |
| 1.1.0, scored | 7,876 | 2,940 (37.3%) | 2,672 (33.9%) | 1,031 (13.1%) | 191 (2.4%) |

The scored episodes are the 7,876 with an absolute effect of at least 0.1 at the query, the ones
behind the reference rows of the suite. In 3,430 of the 7,554 episodes of the first table, the
queried variable is itself an untreated node that a visited regime hides. The regime of the
query step hides it in 1,358 episodes. The prior marks 25,771 of the 64,821 columns of
version 1.1.0 (39.8%) in some regime, so the queried variable carries a mark about as often as
a column in general.

**What this does not show.** A mark says that the prior would have withheld the node in that
regime. The record does not say how a score changes without the column, because no estimator
was run on masked data. The files of version 1.0.0 do not record the regime of a step, so only
the first count exists there.

## 7. The curve of Figure 4

Figure 4 of the paper shows how the effect of a hard intervention on the outcome of `back_door`
changes with the number of steps after the onset. `scripts/fig_effect_decay.py` draws it from 800
continuous-time systems with shared noise. This record draws the same systems again and stores the
curve, so that the sentence on the figure rests on a file.

| Steps after the onset | 0 | 1 | 2 | 3 | 5 | 10 | 13 | 14 | 20 | 35 |
|---|---|---|---|---|---|---|---|---|---|---|
| Mean absolute effect | 0.000 | 0.957 | 0.886 | 1.017 | 0.994 | 0.953 | 0.939 | 0.857 | 0.705 | 0.365 |
| Episodes | 800 | 800 | 800 | 800 | 800 | 795 | 790 | 788 | 752 | 597 |
| Episodes that still hold the treatment | 800 | 800 | 800 | 800 | 799 | 735 | 669 | 643 | 459 | 147 |
| Their mean | 0.000 | 0.957 | 0.886 | 1.017 | 0.994 | 0.979 | 1.024 | 0.948 | 0.964 | 0.982 |
| Mean of the others | n/a | n/a | n/a | n/a | 0.596 | 0.646 | 0.470 | 0.453 | 0.301 | 0.163 |

The effect is the absolute difference of the two arms, in standard deviations of the factual
outcome over its trajectory. The mean peaks 3 steps after the onset, at 1.017. From step 1 to
step 13 it stays between 0.886 and 1.017. Every later mean is lower, at most 0.870, and the
mean falls to 0.365 at step 35. Step 13 is the last one from which every later mean lies below
every mean since step 1, a reading that uses no threshold.

**Why the curve falls.** The generator holds the treatment only inside a window. In these systems
a window has 5 to 56 rows, with a median of 23. While the treatment is held, the mean effect stays
between 0.886 and 1.088 at every step from 1 to 35. After its release the effect fades, and these
episodes average between 0.163 and 0.709. The curve of the figure therefore falls because more and
more windows have closed, and not because the effect fades under a held treatment. At step 10,
735 of 795 episodes still hold the treatment, at step 20 459 of 752, and at step 35 147 of 597. The first
version of this section, of 2026-12-27, said that the decline starts about ten steps after the
peak. That describes the mean over these 800 systems and not the dynamics of a system, so the
sentence was replaced on the same day.

A trajectory that ends before an offset does not contribute to it. The number of episodes
therefore falls from 800 to 597, and the later means are not means over all 800 systems.

## 8. The contrast of the transfer model on the scored queries

Run D of `../review_runs_2026-12/` asks whether the transfer model responds to the intervention
value on synthetic data. Its contrast is the prediction at the intervention value minus the
prediction at the factual treatment value. The record of run D gives the median size of this
contrast over all 6,600 queries of `dot-Continuous-v1`, next to the median effect over the 1,953
scored queries. The two medians describe different sets of queries. This record puts both on
the same set, from the stored predictions of the five checkpoints.

| Queries | Count | Median absolute effect | Median absolute contrast, by checkpoint |
|---|---|---|---|
| All | 6,600 | 0.000 | 0.0003 to 0.0009 |
| Scored, absolute effect of at least 0.1 | 1,953 | 0.477 | 0.0005 to 0.0015 |

On the scored queries the contrast is about 300 to 1,000 times smaller than the effect. The
treatment moves by a median of 1.58 between the two predictions, and the largest contrast of a
checkpoint on these queries is between 0.07 and 0.16. The two predictions fall on different sides
of the factual level in at most 2 of the 1,953 queries. The model therefore responds to the value,
but far too weakly to change a score. Over all queries the comparison would mislead in the other
direction, because 3,079 effects are exactly zero and the median effect is zero to three decimals.

On fresh samples of the model's own training prior the picture is the same: a median contrast of
0.0003 to 0.0010 on the 987 scored of 8,993 queries, against a median effect of 0.532.

## 9. The adjustment sets of the appendix

Appendix B of the paper says which variables the regressions of the reference estimators
condition on. For two of them it names a path that the set leaves open.
`scripts/adjustment_set_audit.py` tests these statements by d-separation in the graph of each
structure, unrolled over consecutive time steps. The back-door and instrument checks use three
steps with the onset in the middle. The front-door checks repeat with one to four steps before
the onset. Until this record the script only printed its verdicts, and a test pinned those on
the back-door and the front-door regressions. It now stores every verdict in
`adjustment_sets.json`. A back-door set or a front-door regression that fails is stored with
one path that it leaves open.

| Statement of the appendix | Verdict in the record |
|---|---|
| Without the history, the self edges and the lagged edge from `X_T-1` to `Y_T` leave back-door paths open in `back_door`, `observed_confounder` and `confounder_mediator` | The set `X_T` is not a valid back-door set in any of the three structures. The one-slice formula of `back_door` and `confounder_mediator` adjusts for it, and that of `observed_confounder` adjusts for nothing. Open path: `A_T <- A_T-1 <- X_T-1 -> Y_T`, through the self edge of `A` and the lagged edge. Every variable of every structure has a self edge |
| The parents of the treatment, `X_T` and `A_T-1`, form a valid back-door set in these three structures | Valid in all three, for the outcome at the onset and one step later. The three structures hide no variable |
| `BackDoorOLS` conditions on `X_T` and `Y_T-1` | Not valid in the three structures. Open path: `A_T <- A_T-1 <- X_T-1 -> Y_T` |
| `IV2SLS` omits `X_T-1` | The instrument is excluded given `X_T-1`. It is not excluded given nothing or given `Y_T-1` |
| `FrontDoorOLS` leaves `M_T <- M_T-1 -> Y_T` open | Its outcome regression on `M_T`, `A_T` and `Y_T-1` is not valid in `front_door`, with that open path. It is valid once `M_T-1` is added |

The record holds 88 verdicts on back-door sets, of which 18 are valid, four on the instrument
and six on the two front-door regressions. Three of the six concern `confounder_mediator`,
where the outcome regression leaves another path open, `M_T <- M_T-1 <- A_T-1 <- X_T-1 -> Y_T`.

The record says which sets a graph makes valid. Which variables an estimator conditions on is
in its code. `BackDoorOLSBaseline` and `IV2SLSBaseline` are in `src/dotime/baselines.py`, and
`FrontDoorOLS` is in `../detection_power_2026-10/scripts/estimators.py`.

Several open paths can share the shortest length. The graph library lists them in an order
that changes with the hash seed of the interpreter, and so from run to run. The script
therefore stores the first in the order of the node names. With the first listed path
instead, 19 of the 70 stored back-door paths differ between the hash seeds 0 and 1.
`tests/test_adjustment_set_audit.py` compares the stored record with a fresh audit.

## 10. The records of the suites on Zenodo

The paper prints one DOI per suite and calls it a concept DOI. A concept DOI names every
record that was published under it and resolves to the latest one. The DOI of a version names
that version only. `zenodo_records.py` asks the public interface of Zenodo for the record of
each of the 11 released versions and compares it with the registry of the package. It also
asks for the list of records of every concept DOI. The stored answers are of 28 December 2026.

| Suite | Concept DOI | Versions, with their record ids |
|---|---|---|
| `dot-Identifiability-v1` | 10.5281/zenodo.20846063 | 1.2.0 (23095083), 1.1.0 (22673322), 1.0.0 (20919553) |
| `dot-RegimeSwitch-v1` | 10.5281/zenodo.20846073 | 1.1.0 (24570950), 1.0.0 (20919599) |
| `dot-Continuous-v1` | 10.5281/zenodo.20845980 | 1.0.0 (20919057) |
| `dot-Generic-100k` | 10.5281/zenodo.20845982 | 1.0.0 (20919177) |
| `dot-SeasonalTrend-v1` | 10.5281/zenodo.23095133 | 1.0.0 (23095134) |
| `dot-Wide-v1` | 10.5281/zenodo.23095147 | 1.0.0 (23095148) |
| `dot-Observed-v1` | 10.5281/zenodo.23095116 | 1.0.0 (23095117) |
| `dot-ContinuousIrregular-v1` | 10.5281/zenodo.23095096 | 1.0.0 (23095097) |

For every version the concept DOI that Zenodo reports is the DOI of the registry, and the DOI
of the version is a different one. Each of these 11 records holds a `manifest.json` and a
`croissant.json`. The checksum of each of their 44 shards equals the checksum that
`tests/data/frozen_fingerprints.json` pins. The comparisons with the release that this file
and Section 12 hold were therefore made on the archived bytes. The script also reads each of
the 11 manifests from Zenodo. Each one lists every shard of its record with an md5 checksum
that equals the checksum of the archive, and the 204,546 episodes that the manifests list
are those of the registry.

**Four further records.** The lists of the eight concept DOIs hold 15 records, four more than
the registry. Each of the four first suites has an upload of 25 June 2026: the records
20846064 (`dot-Identifiability-v1`), 20846074 (`dot-RegimeSwitch-v1`), 20845981
(`dot-Continuous-v1`) and 20845983 (`dot-Generic-100k`). Each carries the version label 1.0.0,
like the registered record that was published one day later, and holds other shards. The
record stores the four under `records_outside_the_registry`.

The registry has named the records of 26 June since the commit `90ecbd3` of that day. The
earliest package on PyPI that holds a registry, 0.1.3 of 15 August 2026, names them too. No
released package therefore asks Zenodo for an earlier record, and the checksums that the
fingerprint test pins are those of the registered ones. The README of the repository and its
documentation are another matter. From 25 June to 2 October 2026 the table of suites of the
README linked the four earlier records, and until 24 August 2026 the page
`docs/benchmarks.md` named their DOIs as the archive of record. Both hold at the tag
`v0.1.3`. The DOI badge of the README led to record 20846064 until 18 December 2026. The
pages of the packages 0.1.3, 0.2.0 and 0.3.0 on PyPI still show that badge, and the page of
0.1.3 shows that table. The source archive of 0.1.3 on PyPI holds that documentation page.
A page or a file of a released package cannot change.

A reader who opens one of these four concept DOIs sees two records with the label 1.0.0. The
registered one carries the note "Per-episode deterministic generation (scheme=perepisode)".
No description says that the earlier record was replaced. A description on Zenodo can be
edited without a new version, which is a step of the authors.

## 11. What the Croissant files lack

Each of the 11 registered Zenodo records holds a `croissant.json`, and the paper cites
Croissant for the metadata of the suites. `croissant_check.py` compares each of these files
with version 1.0 of the Croissant specification and hands it to `mlcroissant` 1.1.1, the
Python library of the Croissant project. All 11 files have the same gaps. The files were
read on 27 December 2026. The four earlier records of Section 10 hold a `croissant.json`
too, which the script does not read.

**Dataset.** The specification lists nine properties as required and also requires
`distribution`. Six of the ten are present: `@context`, `@type`, `description`, `license`,
`name` and `distribution`. Four are missing: `conformsTo`, `url`, `creator` and `datePublished`.
The files give a `citation` sentence and no `citeAs`, which the specification leaves optional.

**Context.** The `@context` has two entries, the vocabulary of schema.org and the prefix `cr`.
It lacks the entries of Appendix 1 of the specification, which map plain keys to terms of
Croissant. The files write `md5`, `field` and `dataType` as plain keys. Under the short context
these keys belong to the vocabulary of schema.org and not to that of Croissant.

**Files.** Every shard has an identifier, a media type and an md5 checksum. No shard has a
`contentUrl`, the address that a loader fetches. No shard has a `name` or a `sha256` checksum,
and every `contentSize` holds `null`. The media type is `application/vnd.apache.parquet`. The
specification names no media type for parquet. Version 1.1.1 of the library chooses its reader
by the media type and reads parquet only under `application/x-parquet`.

**Fields.** No field has the type `cr:Field`. No field has a `source`, the property that ties
a field to a column of the files. The data types carry the prefix `cr`, as in `cr:Float`,
`cr:Integer` and `cr:Text`, and in two files `cr:Boolean`. The specification names them with
the prefix `sc`, as in `sc:Float`. The fields describe 5 of the 12 columns of a shard, and 7 of
14 in the two suites with observation times and masks. No field describes
`intervention_json`, `query_target`, `query_time`, `n_vars`, `length`, `scm_id` or
`metadata_json`. These columns hold the intervention, the query, the sizes, the episode id and
further metadata. The columns `x_obs`, `x_int` and `y_true` hold a list in every row, and so do
`obs_times` and `obs_mask` in the two suites that have them. Their fields describe one value
each. The specification marks a field with several values per record as `repeated`.

**What the library reports.** On a file as released it stops with `KeyError: '@language'`.
`@language` is an entry of the context of Appendix 1. With its standard context and the
declaration of conformance added, the library reports two kinds of errors, the missing
`contentUrl` and the missing type of every field. It calls `citeAs` and `datePublished`
recommended. It does not mention `url` or `creator`.

**A repaired file, by hand.** For `dot-Identifiability-v1` 1.2.0 we wrote a description with
the standard context, the four missing properties, a `contentUrl`, the media type
`application/x-parquet`, and typed fields with a `source` and the mark `repeated`. The library
accepted it and read the first three episodes. In the five columns that the file describes they
equal the first rows of the archived shard. With the media type of the released files in its
place, the library accepted the description and stopped at the first shard. Without the mark
`repeated` it still returned the lists. The record does not hold this test.

**The mirror.** The Hugging Face Hub generates a Croissant description of its own for each
mirrored suite, from its parquet conversion of the repository. The eight descriptions declare
version 1.1 of the specification and describe every column of a shard. Of the ten required
properties only `datePublished` is missing. The library accepts each description and calls
`citeAs`, `datePublished` and `version` recommended. Such a description belongs to the latest
state of a repository and names no version of a suite. The record holds these facts for all
eight suites. It does not hold a read of the data. In a test by hand on two of the eight
suites, the library read the first three episodes of `dot-Continuous-v1` and of
`dot-Observed-v1` through these descriptions. They equal the first rows of the archived shards
in every column.

**What follows.** A reader can open a `croissant.json` as JSON and find the name, the licence,
the checksums and the described columns. A Croissant loader cannot read an episode through
it. Through the description of the mirror it can, as the test by hand showed for two suites.
A statement that the suites carry Croissant metadata therefore holds for the presence of the
files and for the descriptions of the mirror. It does not hold for the use of the archived
files by a loader. The package reads neither. It finds the shards through `manifest.json`. The
released files are unchanged. A corrected file needs a new version of each Zenodo record,
which keeps the concept DOI.

**Where the statement stands outside the paper.** Read on 28 December 2026, and unchanged. The
record does not hold these texts. The description of each of the 15 Zenodo records, the four
of Section 10 included, says "parquet shards + manifest + Croissant metadata". Each of the 15
records and each of the eight mirror repositories holds a `README.md` with the line "Schema:
parquet shards + `manifest.json` (md5-checksummed), Croissant metadata." The card under each
of the 11 version tags of the mirrors carries the line too. Each mirror repository also holds
a `croissant.json` next to its shards, apart from the description that the Hub generates. For
six suites it is the file of the archive. For `dot-Continuous-v1` and `dot-Generic-100k` it
differs from that file in its citation text only. The pages of the packages 0.1.3, 0.2.0 and
0.3.0 on PyPI say "Zenodo DOIs and Croissant metadata". The hosted documentation says "Each
has a Zenodo DOI and Croissant metadata" on its page on the suites, both in the build of the
main branch and in the build of the latest release, 0.3.0. The source archives of the three
packages on PyPI hold that page with the same sentence.

A description on Zenodo can be edited, and a dataset card changes with a commit on the Hub.
The documentation build of the main branch changes with a commit, and that of the latest
release with the next release. A file of a Zenodo record and the page and the files of a
released package version cannot change. A tag of a mirror shows the card of the commit that
it points at. The upload script sets the tag of a version anew at the newest commit of the
mirror with every upload of that version.

## 12. A full regeneration of every released version on a laptop

The paper says that every suite regenerates from its seeds on a laptop. The tests
regenerate 13 to 46 pinned rows of each released version. A record of September 2026,
`../audit_2026-09/frozen_regeneration.json`, holds a full regeneration of two versions and
does not name its machine. This record regenerates every episode of all 11 released
versions from the release configuration and the seeds. It compares each one with the released
row of the cached copy. Section 10 shows that the cached shards have the checksums of the
archive.

**Code.** The run started from a clean clone of this repository at commit `888c202`, and the
clone was unchanged at the end. The package code is that of the commit. Its version string is
0.3.0, which the record stores. The commit is later than the release 0.3.0 on PyPI, and the
record does not store the commit.

**Machine.** A notebook with the processor AMD Ryzen 7 7840HS, which has 8 cores and 16
hardware threads. The operating system reports 32.4 GB of memory, counted in units of 10^9
bytes. The run used 8 worker processes with one thread each, under Linux with Python
3.14.4, torch 2.10.0+cu128 and numpy 2.4.2. It set `OMP_NUM_THREADS=1` and ran under `nice`.
The record names no host and no account.

| Version | Episodes | Seconds | Columns equal to the release in every episode |
|---|---|---|---|
| `dot-Identifiability-v1` 1.0.0 | 10,800 | 78 | 9 of 12 |
| `dot-Identifiability-v1` 1.1.0 | 10,800 | 78 | 11 of 12 |
| `dot-RegimeSwitch-v1` 1.0.0 | 9,999 | 242 | 11 of 12 |
| `dot-Continuous-v1` 1.0.0 | 9,999 | 74 | 11 of 12 |
| `dot-Generic-100k` 1.0.0 | 100,000 | 1,247 | 11 of 12 |
| `dot-Identifiability-v1` 1.2.0 | 12,150 | 91 | 12 of 12 |
| `dot-SeasonalTrend-v1` 1.0.0 | 10,000 | 62 | 12 of 12 |
| `dot-Wide-v1` 1.0.0 | 10,000 | 2,553 | 12 of 12 |
| `dot-Observed-v1` 1.0.0 | 10,800 | 79 | 14 of 14 |
| `dot-ContinuousIrregular-v1` 1.0.0 | 9,999 | 115 | 14 of 14 |
| `dot-RegimeSwitch-v1` 1.1.0 | 9,999 | 207 | 12 of 12 |
| All 11 versions | 204,546 | 4,826 | n/a |

The run took about 80 minutes. `dot-Wide-v1` took about 43 minutes and `dot-Generic-100k`
about 21 minutes. Each of the nine other versions took between 62 and 242 seconds. These
are wall-clock times of one run on a machine that did other light work, so they vary from run
to run. The seconds of a version cover the regeneration and the comparison of its episodes.
Each chunk of 250 episodes also reads its shard again and checks its checksum. The times are
therefore upper bounds for the generation and no benchmark.

Every difference from a release is a documented one. The six versions without a difference
include `dot-Observed-v1` and `dot-ContinuousIrregular-v1`, whose shards have two more
columns, for observation times and masks. In the five other versions `metadata_json` differs in
every episode, because their released metadata predates keys that the package writes now. The
script checks that every released key is still present with an equal value. The one exception
is `y_causal_effect` in the first release of `dot-Identifiability-v1`, which must equal the
released `y_true`. In that release `x_obs` also differs in 7,713 episodes and `structure` in
1,350. The released `x_obs` has another column order with the hidden variables unmasked. The
erratum in `docs/benchmarks.md` describes this and the `y_causal_effect` field. The 1,350
episodes of `bi_variate` were released under the older label `rct_no_confounding`, which the
loader maps to the current one. The script checks each difference row by row and writes
nothing if one is not explained.

The comparison asks for identical values in every column. Float results can differ in the
last bit between processors and library builds. The equality was therefore observed in this
one environment and says nothing about another one. The entry `known_differences` of the
record describes `metadata_json` with the words "Every version". That wording is older than
the six later versions, whose metadata does not differ. The counts of the table are what the
run found.

## 13. The rows that hold the treatment in the continuous-time suites

The files of `dot-Continuous-v1` and `dot-ContinuousIrregular-v1` list one step of an
intervention, its onset. The audit of the suites (`../suite_audit_2026-12/`) therefore checks
the treatment column at that row only. `window_runs.py` follows the column of the intervened
arm from the onset and measures the unbroken run of rows that hold the intervention value. In
all 19,998 episodes the onset row holds the value, the row before it does not, and the run
ends before the last row.

| Suite | Episodes | Rows that hold the value | First to last held row | With one row on each side | Onset row |
|---|---|---|---|---|---|
| `dot-Continuous-v1` 1.0.0 | 9,999 | 20 to 60 | 9.5% to 29.6% | 10.6% to 30.7% | 30.2% to 89.9% |
| `dot-ContinuousIrregular-v1` 1.0.0 | 9,999 | 12 to 78 | 6.8% to 29.9% | 10.1% to 32.5% | 30.1% to 90.1% |

The last three columns are shares of the time span of a trajectory, from its first to its last
observation. The prior draws the length of a window as 10% to 30% of the span and starts it at
least 30% of the span after the first observation. The script reads the two bounds of the
length from the default of the prior, which both release configurations use.

**The test.** The simulator holds the treatment at the rows whose time lies inside the window,
and both edges of a window fall between two observations. The time from the first to the last
held row is therefore shorter than the window, and the time from the row before the run to the
row after it is longer. A run contradicts the stated window if the first time exceeds 30% of
the span, if the second stays below 10%, or if the onset lies before 30%. No episode does. A
comparison of the held rows themselves with 10% would reject correct episodes. On the
irregular grids, whose gaps reach four time units, the held rows of one episode cover 6.8% of
the span.

The build of `dot-ContinuousIrregular-v1` records the last row of the window in the metadata
of each episode, from the time stamps. The run ends at that row in all 9,999 episodes. The
runs have 20 to 60 rows on the regular grid, 17 to 65 on the jittered one and 12 to 78 on the
Poisson one, with 3,333 episodes each. In no episode of either suite does the treatment column
hold the value at a row outside the run.

**What this does not show.** The two tests bound a window from inside and from outside, each
by one gap between observations. They cannot confirm its length more exactly than that, and
they say nothing about the Euler steps between two observations. The value outside the run is
compared exactly, so a row close to the value does not count. All 19,998 interventions are
hard ones, so the record does not concern soft or time-varying interventions.

## 14. The instrument estimator where it answers

`IV2SLS` returns the mean before the onset when its first stage explains less than 10% of the
variance of the treatment. Its contrast is then exactly zero, and the contrast sign counts a
zero as wrong. On `instrumental_variable` of `dot-Identifiability-v1` 1.2.0 it gives no answer
in 915 of the 1,350 episodes (67.8%) and in 579 of the 837 scored ones (69.2%). Its pooled
contrast sign of 0.270 therefore says little about its estimates. `instrument_answers.py`
scores it against the unadjusted regression `NaiveOLS` on each of the two groups, from the
stored predictions of `../detection_power_2026-10/`.

| Episodes | Score | Count | `IV2SLS` | `NaiveOLS` | Difference |
|---|---|---|---|---|---|
| `IV2SLS` answers | Contrast sign | 258 | 0.876 | 0.930 | -5.4 [-10.5, -0.8] |
| | Effect sign | 258 | 0.798 | 0.829 | -3.1 [-7.8, +1.9] |
| | Effect RMSE | 435 | 0.678 | 0.437 | +0.241 [+0.097, +0.385] |
| `IV2SLS` gives no answer | Contrast sign | 579 | 0.000 | 0.933 | -93.3 [-95.2, -91.2] |
| | Effect sign | 579 | 0.530 | 0.805 | -27.5 [-31.1, -23.5] |
| | Effect RMSE | 915 | 0.669 | 0.432 | +0.236 [+0.151, +0.319] |

The differences of the two signs are in percentage points. The intervals follow the convention
of the study and of `../contrast_sign_2026-12/`, whose functions the script calls: 2,000
resamples of the episodes that the column Count gives, drawn with the seed 20261001 and paired
between the two estimators, and the 2.5% and 97.5% quantiles of the resampled differences.

Where it answers, `IV2SLS` still trails the unadjusted regression on the contrast sign, by 5.4
points with an interval from 0.8 to 10.5. The difference rests on 36 of the 258 episodes: `IV2SLS`
alone finds the sign in 11 and `NaiveOLS` alone in 25. On the effect sign the interval includes
zero. Its effect RMSE is higher by 0.241. `NaiveOLS` scores 0.930 and 0.933 on the contrast
sign of the two groups, so the episodes with an answer are not easier for it.

**What this does not show.** The estimator itself selects the episodes with an answer, by the
strength of its first stage, so the two groups are no random split. The comparison is no test
of identification either. The instrument of this structure is excluded only given `X_T-1`
(Section 9), which `IV2SLS` omits. The breakdown is exploratory, and the interval of the
contrast sign ends close to zero.

## 15. The false effects by the distance of the intervention and by the history

`observed_confounder` and `unobserved_confounder` of `dot-Identifiability-v1` 1.2.0 have no
path from the treatment to the outcome. Every effect is zero there, so a contrast of at least
0.1 in absolute value is a false effect. The detection-power study stores the rate of such
contrasts for each estimator. `false_effect_strata.py` splits that rate in two ways, from the
stored predictions. The first is the distance between the intervention value and the factual
treatment of the onset row, in thirds of the 1,350 episodes of a structure. The second is
the number of steps before the onset, in the five bins of `../review_runs_2026-12/`.

| Structure | Estimator | All episodes | Nearest third | Middle third | Farthest third | Median slope |
|---|---|---|---|---|---|---|
| `observed_confounder` | `BackDoorOLS` | 47.9% | 12.7% | 50.9% | 80.0% | 0.078 |
| | `NaiveOLS` | 45.0% | 11.3% | 49.1% | 74.4% | 0.072 |
| | `do-SVAR` | 36.4% | 6.4% | 38.9% | 63.8% | 0.052 |
| `unobserved_confounder` | `NaiveOLS` | 49.4% | 14.9% | 57.1% | 76.2% | 0.088 |
| | `do-SVAR` | 47.7% | 13.3% | 56.7% | 73.1% | 0.082 |

The thirds are cut at distances of 0.87 and 2.01 on `observed_confounder` and of 0.88 and 2.04
on `unobserved_confounder`. The slope is the contrast divided by the distance, and its true
value is zero. The threshold of 0.1 is absolute, and the contrast of a regression is its slope
times the distance. The median slope of `BackDoorOLS`, 0.078, reaches the threshold at a
distance of 1.28, and the median distance is 1.38. `BackDoorOLS` is left out on
`unobserved_confounder`, where it does not read the value.

| Estimator on `observed_confounder` | 10 to 30 steps | 31 to 60 steps | 61 to 100 steps | 101 to 150 steps | 151 to 189 steps |
|---|---|---|---|---|---|
| Episodes | 142 | 222 | 300 | 388 | 298 |
| `BackDoorOLS` | 69.7% | 58.1% | 47.7% | 45.1% | 33.6% |
| `NaiveOLS` | 62.7% | 51.8% | 44.0% | 42.8% | 35.2% |
| `do-SVAR` | 0.0% | 36.9% | 44.0% | 45.1% | 34.2% |

A longer history halves the rate of `BackDoorOLS`, from 69.7% to 33.6%. `do-SVAR` abstains on
all 142 episodes with at most 30 steps and on 28.8% of the next bin, which lowers its rate
there. Neither split replaces the other. Within every bin of the history, the rate of
`BackDoorOLS` rises from the nearest to the farthest third, by a factor of 2.4 to 10.5:

| History | Nearest third | Middle third | Farthest third |
|---|---|---|---|
| 10 to 30 steps | 36.7% of 49 | 84.1% of 44 | 89.8% of 49 |
| 31 to 60 steps | 16.2% of 74 | 67.9% of 78 | 91.4% of 70 |
| 61 to 100 steps | 10.6% of 113 | 55.1% of 89 | 83.7% of 98 |
| 101 to 150 steps | 7.1% of 113 | 46.9% of 130 | 73.1% of 145 |
| 151 to 189 steps | 6.9% of 101 | 26.6% of 109 | 72.7% of 88 |

With a long history and a near value, 7 of 101 episodes show a false effect. The adjusted
and the unadjusted regression differ by 2.9 points over all episodes, far less than either
split moves the rate. The record holds the same tables for the other estimators and for
`unobserved_confounder`.

**What this does not show.** The splits say where the false effects occur and do not separate
their causes. `BackDoorOLS` leaves a back-door path open on this structure (Section 9), and a
biased slope crosses the threshold sooner at a large distance, just as a noisy one does. The
breakdown is exploratory. The cuts between the thirds come from the data, the cells of the
last table hold 44 to 145 episodes, and the record gives no interval for them.

## Gates

`claim_check.py` stops without writing if a stored value is not reproduced:

- The pooled and the trained difference of each registered test, with the bootstrap interval.
- The loss of P5 and its two sample sizes.
- The two stored medians and the number of diverged episodes.

`claim_check.py` and `query_rule.py` log the target statistics of both arms. They stop if an arm
is not finite, does not vary, or is zero on more than half of the queries.

`regime_hidden_nodes.py` stops if the sampled graphs of any episode are not the released ones.
It also stops if an episode queries a treated variable, or if an episode with a marked query is
missing from the count of episodes with an untreated marked column. For the scored episodes of
version 1.1.0 it reads the effect at the query. It logs the target statistics of both arms,
stops on a degenerate arm, and stops if the number of scored episodes is not the 7,876 of the
reference rows in `../regime_v1_1/`.

`effect_decay.py` logs the target statistics of both arms and stops on a degenerate arm. It also
stops if the arms of a system differ before the onset, or if its curve differs from the curve of
the figure script.

`transfer_contrast.py` logs the target statistics of both arms and stops on a degenerate arm. It
also stops if it does not reproduce the number of queries, the number of scored queries and the
two medians that the record of run D stores.

`scripts/adjustment_set_audit.py` reads no target and draws no random number.

`zenodo_records.py` reads no target. It stops if a released version has no pinned fingerprints,
if a concept DOI or a version label differs from the registry, or if the DOI of a version is
the concept DOI. It also stops if a registered record lacks `manifest.json` or
`croissant.json`, if the shards of a registered record are not the pinned ones by name and
checksum, or if the number of versions differs from the number of pinned versions. It also
stops if a manifest that it read does not have the checksum that Zenodo reports for it, does
not list every shard of its record with the checksum of the archive, or lists another number
of episodes than the registry. It also stops if the list of a concept DOI is incomplete or
lacks a registered record.

`croissant_check.py` reads no target. It stops if a file that it reads does not have the
checksum of the Zenodo record.

The full regeneration writes no suite. It compares every regenerated row with the released
row, in every column that the release stores. It stops without writing if a row differs from
the release in a way that no documented difference explains. The target statistics of the
released rows are stored elsewhere. The manifests of six versions hold them, and
`../audit_2026-09/frozen_target_qa.json` holds those of the five others.

`window_runs.py` reads no target. It stops if an onset row does not hold the intervention
value, if a run touches an end of a trajectory, or if a run contradicts the stated window in
one of the three ways of Section 13. It also stops if a run of `dot-ContinuousIrregular-v1`
does not end at the row that the files record as the end of the window.

`instrument_answers.py` and `false_effect_strata.py` log the target statistics of both arms and
stop on a degenerate arm. The first stops if it does not reproduce 11 stored values. These are
the share of abstentions, the number of answers on scored episodes, the accuracy on them and
the effect RMSE of the study, and the number of scored episodes, the share of zero contrasts
and the pooled contrast sign of both estimators of `../contrast_sign_2026-12/`. The accuracies
of its two groups must also average to the pooled one. The second stops if it does not
reproduce 25 stored values, the rate of every estimator on each structure and the numbers of
episodes and the rates by history of `../review_runs_2026-12/`. It also stops if a null-effect
structure holds an effect or a distance of zero.

# Changelog

All notable changes to `dotime` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `docs/benchmarks.md` has a datasheet section after Gebru et al. (motivation, composition,
  collection, labelling, uses, distribution, maintenance) with the current version, the
  episode count and the pairing of every suite.
- `results/reference/audit_2026-11/zero_effect_by_activation.json` with its script: on 9,991
  new shared-noise pairs of the seven structures with a path from the treatment to the
  outcome, 2,502 of the 2,504 exactly-zero effects occur where a rectified activation, ReLU
  or tanh(ReLU), lies on that path.
- `results/reference/suite_audit_2026-12/`: one audit of every episode of the seven suites
  with shared noise, hidden variables included. No episode of the 72,947 fails.
- `results/reference/contrast_sign_2026-12/`: paired intervals for the sign of an
  estimator's own contrast on `dot-Identifiability-v1` 1.2.0, from the public predictions of
  the detection-power study.
- `scripts/adjustment_set_audit.py` also checks the two regressions of the front-door
  estimator, over several history lengths, and prints a path that a set leaves open. The
  shipped regression of the outcome on the mediator leaves a path through the mediator of
  the previous step open. `tests/test_adjustment_set_audit.py` pins the verdicts.
- `results/reference/review_runs_2026-12/`: six runs with rules that were published first.
  TabPFN 2.6 and Chronos-2 on all episodes of `dot-Identifiability-v1` 1.2.0, the front-door
  regression with the lagged mediator, a nonlinear back-door regression, the transfer model
  on synthetic data, its warfarin error without the subject's own scale, and
  `dot-ContinuousIrregular-v1` rebuilt with fine Euler steps.
- `docs/benchmarks.md` names three defaults that new work should change
  (`regime_canonical_weights`, `--exclude-self-queries` and the Euler step of the
  continuous-time generator) and describes the contrast sign.
- `results/reference/claim_check_2026-12/`: five statements of the paper recomputed from
  stored results and released files. The registered tests of the PFN split by trained
  structure, the interval of prediction P5 with many resamples, the effect error where
  `do-SVAR` abstains, the size of the generic graphs that survive the retries, and the rule
  that picks the query of `dot-Wide-v1` and `dot-RegimeSwitch-v1`.
- `results/reference/claim_check_2026-12/` also names the hidden nodes of
  `dot-RegimeSwitch-v1`. The prior marks them, the builder loses the marks, and both versions
  release them as ordinary columns. In version 1.1.0 this concerns 8,889 of 9,999 episodes.
- `results/reference/transfer/input_controls.json` with its script: the mean of the input
  rows reaches the published lift of the wind tunnel probe, and a falling straight line
  reaches a mean correlation of 0.88 on the warfarin probe.
- `docs/benchmarks.md` lists the draws that a build repeats until a condition holds, and
  says that the query of the two larger suites follows the largest effect.
- `results/reference/claim_check_2026-12/effect_decay.json` with its script: the mean
  absolute effect and the number of episodes at every offset of the 800 continuous-time
  back-door systems that `scripts/fig_effect_decay.py` draws, split by whether the treatment
  is still held. The mean falls because treatment windows end. While the treatment is held,
  it stays between 0.89 and 1.09 standard deviations.
- `results/reference/claim_check_2026-12/transfer_contrast.json` with its script: the size
  of the transfer model's contrast on the 1,953 scored queries of `dot-Continuous-v1`, from
  the stored predictions of the review runs. Its median is 0.0005 to 0.0015 by checkpoint,
  against a median effect of 0.48.
- `docs/benchmarks.md` says what `VAR-OLS` computes. It is fitted to every row of the
  factual trajectory and forecasts the step after its end.
- `scripts/adjustment_set_audit.py` stores its verdicts in
  `results/reference/claim_check_2026-12/adjustment_sets.json` and names a path for every
  back-door set that leaves one open. It also tests the set of the one-slice formula and
  lists the self edges of every structure. Open paths of equal length are settled by the
  node names, so that the record does not depend on the hash seed of the interpreter.
  `tests/test_adjustment_set_audit.py` compares the record with a fresh audit.
- `results/reference/claim_check_2026-12/zenodo_records.json` with its script: what Zenodo
  reports for each of the 11 released suite versions. Every DOI of the registry is the
  concept DOI of its registered records. Each of these 11 Zenodo records holds a
  `croissant.json`, and each of their shards has the checksum that the fingerprint test
  pins. The manifest of each of the 11 lists each shard with that checksum. The file also
  lists every Zenodo record under each concept DOI. There are 15, four more than the
  registry. Each of the four first suites has an upload of 25 June 2026 with the version
  label of the registered record of the next day and other shards.
- `results/reference/claim_check_2026-12/croissant_check.json` with its script: what the 11
  released Croissant files lack against version 1.0 of the specification. Four of the ten
  required properties of a dataset are missing, no shard has a `contentUrl`, and no field
  has the type `cr:Field` or a `source`. The shards declare a media type under which
  `mlcroissant` 1.1.1 reads no parquet, and the list columns are described as single values.
  A Croissant loader cannot read an episode through these files. The Hugging Face Hub
  generates a description of its own for each mirrored suite. The record holds that the
  library accepts all eight. A test by hand read episodes of two suites through them.
- `dotime._fingerprint.machine_record` describes the processor, the cores, the memory and the
  chassis of a machine, and reads no host or user name. `scripts/build_release.py` writes it
  to `build_manifest.json`.
- `scripts/fingerprint_frozen_suites.py --full` takes `--versions`, also for the first
  release of `dot-Identifiability-v1`. Its record counts every column that the release
  stores and names the number of workers and the machine.
  `results/reference/claim_check_2026-12/laptop_regeneration.json` holds a run over all 11
  released versions on a notebook with 8 cores. All 204,546 episodes were regenerated and
  compared with their release in about 80 minutes, and every difference is a documented one.
- `results/reference/claim_check_2026-12/regime_hidden_nodes.json` also counts the episodes of
  `dot-RegimeSwitch-v1` whose queried variable the prior marks as hidden. In version 1.1.0 a
  visited regime hides it in 3,430 of the 9,999 episodes, and the regime of the query step in
  1,358. Neither version queries a treated variable.
- `results/reference/claim_check_2026-12/window_runs.json` with its script: the rows that hold
  the treatment at its value in `dot-Continuous-v1` and `dot-ContinuousIrregular-v1`, whose
  files list only the onset. The value is held over an unbroken run of 12 to 78 rows in all
  19,998 episodes, and no run contradicts the window of 10% to 30% of the time span that the
  prior states.
- `results/reference/claim_check_2026-12/instrument_answers.json` with its script: `IV2SLS`
  against `NaiveOLS` on the episodes of `instrumental_variable` where the instrument estimator
  gives an answer, 258 of the 837 scored ones. Its contrast sign is 0.876 against 0.930, a
  difference of 5.4 points with a paired interval from 0.8 to 10.5. The breakdown is
  exploratory.
- `results/reference/claim_check_2026-12/false_effect_strata.json` with its script: the
  false-effect rate on the two null-effect structures of `dot-Identifiability-v1` 1.2.0, by
  the distance between the intervention value and the factual treatment and by the length of
  the history. For `BackDoorOLS` on `observed_confounder` it is 12.7%, 50.9% and 80.0% across
  the thirds of the distance. The breakdown is exploratory.
- `docs/benchmarks.md` gives a rule for comparing a model with the reference rows by what the
  model reads at test time, and says what the TabPFN and Chronos-2 rows compute. It also says
  that `load_benchmark` filters nothing, and it gives one filter for `dot-Generic-100k` 1.0.0
  that drops the episodes with a zeroed arm or an unreachable query and the columns of hidden
  nodes. The filter keeps 33,909 of the 100,000 episodes.

### Changed
- The erratum in `docs/benchmarks.md` said that `dot-RegimeSwitch-v1` has none of the column
  issues. It now lists the visible hidden nodes of both versions.
- `docs/benchmarks.md` notes that the released manifest of `dot-ContinuousIrregular-v1`
  1.0.0 records `pair_mode: interventional` although the arms of the suite share their
  noise. The field was the default of the build script, the continuous-time generator does
  not read it, and the evaluation scripts measure the pairing on the episodes.
- The erratum table of `docs/benchmarks.md` lists the nodes that the generic prior drops
  out and that `dot-Generic-100k` 1.0.0 releases as visible columns. At least 38,816 of the
  100,000 episodes hold one, counted from the graph sidecar of the suite. The sidecar loses
  the marks of the regime-switching episodes.
- The installation notes name the extras that `load_benchmark` and the evaluation scripts
  need, `dotime[hf,evaluation]`. The plain install and `dotime[all]` cannot load a suite.
- `scripts/fig_effect_decay.py` follows the outcome of an episode and not its queried
  variable, which is the confounder in 238 of the 523 episodes of the figure. The mean effect
  at its peak is 1.02 standard deviations instead of 0.58.
- The docstring of `NaiveOLSBaseline` says how it reads soft and time-varying interventions.
  Four docstrings credit the ported prior code and the Do-PFN paper by their authors.
- The audit of the suites no longer says that the prior of `dot-RegimeSwitch-v1` has no
  hidden variable. The builder of the regime-switching systems loses the marks.
- `docs/leaderboard.md` says that its two PFN rows do not test interventional training. The
  observational checkpoint was trained on an all-zero target, and the paper withdraws the
  claim that the interventional model beats it. The bold marks on that comparison are gone.
  The README of `results/reference/structure_matched/` carries the same note, because its
  gap sweeps used checkpoints with this defect.
- The record of the detection-power study notes that the lower end of the interval of P5
  depends on the bootstrap seed, and that `do-SVAR` leads the pooled effect error through
  its abstentions.

- The README of `results/reference/review_runs_2026-12/` set the median contrast of the
  transfer model over all 6,600 queries, 0.0003 to 0.0009, next to the median effect of the
  1,953 scored ones, 0.48. It now names both sets.
- The README of `results/reference/suite_audit_2026-12/` calls its three checks necessary
  and not sufficient.
- `results/reference/prereg_2026-09/DEVIATIONS.md` introduces its three entries as three. The
  sentence had said two since the third entry was added on 2026-10-02.

### Fixed
- `episode.intervention.values(t)` returns the imposed value for the trajectory profiles of a
  loaded suite. It returned 0 at every step without an error, because JSON stores the time
  steps as text and the lookup used integers. `TrajectoryIntervention` now turns text steps
  into integers. This concerns 519 episodes of `dot-RegimeSwitch-v1` 1.0.0, 520 of 1.1.0,
  527 of `dot-Wide-v1` and 5,087 of `dot-Generic-100k`. The released files are correct, and
  no published row reads a loaded profile.
- The manifest of a continuous-time suite records `pair_mode: counterfactual`.
  `scripts/build_release.py` wrote `interventional`, its default for a config without the
  key, although the continuous-time generator always shares the noise of the two arms.
  `dotime._build.suite_pair_mode` returns the pairing that a suite config produces, and a
  continuous-time config that asks for `pair_mode: interventional` is refused before any
  episode is built. The episode specs of every released config are unchanged, and so are
  the released files. The manifest of `dot-ContinuousIrregular-v1` 1.0.0 keeps its value.
- The regressions `NaiveOLS`, `BackDoorOLS`, `LaggedBackDoorOLS` and `IV2SLS` read a do-value
  of any number type. They tested for a Python `int` or `float` and took every other type for
  a time-varying intervention. With a `numpy.float32` element of the released arrays, a numpy
  integer or a tensor they predicted at the mean treatment, and no error said so.
  `dotime.interventions.scalar_do_value` now reads the value. A value that is no number,
  array, tensor or callable raises a `TypeError`. The released suites store Python numbers
  and time-varying profiles only, so no published result changes.
- The `DoOverTimePFN` baseline and the evaluators `dotime-eval-pfn`, `dotime-eval-chronos`
  and `dotime-eval-tabpfn` read the do-value the same way. For other number types the first
  two passed 0 to the model, the third held the mean treatment, and the last one predicted
  the mean outcome.

## [0.3.0] - 2026-11-26

### Added
- Suite released with this version:
  - `dot-RegimeSwitch-v1` 1.1.0: Zenodo `10.5281/zenodo.24570950`, a new version under the
    concept DOI `10.5281/zenodo.20846073`, Hugging Face tag `v1.1.0`.
- The vendored Do-Over-Time-PFN (`dotime.models`) mirrors the options the training
  repository added in its October 2026 recovery program, so pilot and future
  pre-registered checkpoints load here: `query_a_ref` (the treatment's normalised
  factual onset value on the query token), `stat_tokens="ols_a"|"ols_path"`
  (in-context regression statistics added to the variable tokens,
  `dotime.models.stat_tokens`), `joint_branch` (`dotime.models.joint_encoder`) and
  `role_embed` (learned vectors that mark the treated and the queried token). All
  default off and leave legacy checkpoints and their predictions unchanged.
- `episode_to_batch_interp` (`dotime.reference.pfn`) builds the do-value under the
  checkpoint's own convention, read from its `data` block (`model.input_convention`):
  the legacy `v / sd` or the centred `(v - mu) / sd`, and always emits `a_ref_norm`.
- `LaggedBackDoorOLS` and `LaggedBackDoorOLS-L3` (`dotime.baselines.LaggedBackDoorOLSBaseline`):
  the back-door regression with one or three lags of the treatment, the adjustment set and the
  outcome in its design. Both are opt-in by name and are not part of the default reference
  table. The registered test in `results/reference/lagged_backdoor_2026-10/` did not confirm
  that the lagged set lowers the false-effect rate on `observed_confounder` (0.464 against
  0.479 for `BackDoorOLS`).
- Regime-switching pairs can share their noise. `RegimeSwitchingTemporalSCM.freeze_noise`
  pre-draws one noise realisation and one regime path, which both `sample_*` calls then
  reuse, as `TemporalSCM.freeze_noise` does for the other SCMs (`clear_noise` drops them,
  `frozen_regime_path` reports the path). `DoTime.generate_regime_pair` takes
  `pair_mode="counterfactual"`: the arms then agree exactly before the onset and their
  difference is a per-episode effect. Until now the arms of a regime pair were independent
  draws by construction, because the simulator skips the noise draw of a variable under a
  hard intervention and each arm took its own regime path from numpy's global generator.
  An SCM that never freezes draws exactly what it drew before.
- A `generator: regime` suite accepts `prior_config`, `query_row: window_end`,
  `pair_mode: counterfactual` and `amplitude_limit`. Setting any of them builds through
  the new `regime_configured` spec kind of `dotime._build`, which passes the config to the
  prior and seeds numpy's global generator for every episode. That generator draws the
  regime path of each arm of an interventional pair, and no build path seeded it before. A
  counterfactual episode with `record_graph` records the shared regime of every step as
  `metadata["graph"]["regime_path"]`. With `amplitude_limit` an episode is resampled
  while a value of either arm exceeds the limit, because stabilising each regime on its
  own does not bound a system that switches between regimes. A suite that sets none of the keys keeps the specs
  and the episodes of `dot-RegimeSwitch-v1` 1.0.0. Options that only generic suites read
  (`chain_prob`, `regime_switching_prob`, `latent`, `tier_n_edges`) are now refused on a
  regime suite. They were forwarded into its specs and ignored.
- `scripts/release_config_regime_v1_1.yaml` builds `dot-RegimeSwitch-v1` 1.1.0: the recipe
  and seeds of 1.0.0 with `regime_canonical_weights` (in the package since 0.2.0), the
  recommended hardening, ten stability retries, an amplitude limit of 50, shared noise and
  the query at the end of the intervention window. `results/reference/regime_v1_1/` holds
  its design pilot, the validation of the release build and its reference rows, and its folder
  `independent_arms/` the first candidate, on which no reference estimator beat the
  pre-onset mean. On the released suite the reference estimators do not separate either:
  the pre-onset mean scores 0.620 and `NaiveOLS` 0.628 in effect-sign accuracy.
  `results/reference/regime_weights/` now measures the repair together with the
  hardening (1 of 600 episodes diverges, against 387 of 600 without it).

### Changed
- `load_benchmark("dot-RegimeSwitch-v1")` returns version 1.1.0. Its trajectories,
  targets and query rows differ from those of 1.0.0, in which every variable is
  independent noise, so numbers from the two versions are not comparable. Pin
  `version="1.0.0"` to load the first release.
- `scripts/release_2026_10.sh` stops before any upload when the registry of the interpreter
  in `PY` does not name a version in the run directory, and prints the title and the
  description that Zenodo will publish. The upload scripts take that text and the choice
  between a new version and a new record from the registry, and the read-only plan of
  `--check` printed the same lines for a registry that still named the previous version.
- `load_dotpfn` refuses a checkpoint whose weights do not match its config instead of
  loading it partially. Every checkpoint behind a published number (the s9 series of
  Tables 3 and 4, s10, s11, the nine pre-registered s13 runs) loads completely; only
  pre-s9 experimental checkpoints with an older mixer layout are refused, and those were
  previously scored with freshly initialised attention weights.

## [0.2.0] - 2026-10-02

### Added
- Suites released with this version:
  - `dot-Identifiability-v1` 1.2.0: Zenodo `10.5281/zenodo.23095083`, a new version under the concept
    DOI `10.5281/zenodo.20846063`, Hugging Face tag `v1.2.0`.
  - `dot-Wide-v1` 1.0.0: Zenodo `10.5281/zenodo.23095148` (concept `10.5281/zenodo.23095147`), Hugging Face `thummd/dot-Wide-v1`.
  - `dot-SeasonalTrend-v1` 1.0.0: Zenodo `10.5281/zenodo.23095134` (concept `10.5281/zenodo.23095133`), Hugging Face `thummd/dot-SeasonalTrend-v1`.
  - `dot-Observed-v1` 1.0.0: Zenodo `10.5281/zenodo.23095117` (concept `10.5281/zenodo.23095116`), Hugging Face `thummd/dot-Observed-v1`.
  - `dot-ContinuousIrregular-v1` 1.0.0: Zenodo `10.5281/zenodo.23095097` (concept `10.5281/zenodo.23095096`), Hugging Face `thummd/dot-ContinuousIrregular-v1`.
  - The nine s13 checkpoints: Hugging Face `thummd/do-over-time-pfn`, folder `s13/`.
- `dotime-eval-tabpfn` and `dotime-eval-chronos` score direction accuracy on
  the level and on the causal effect for every arm and take `--dir-target
  {level,effect}` to choose which fills `dir_acc` (`dotime.reference._scoring`).
- Frozen fingerprints now cover ten versions: the five released ones plus
  dot-Identifiability-v1 1.2.0, dot-SeasonalTrend-v1, dot-Wide-v1, dot-Observed-v1
  and dot-ContinuousIrregular-v1 1.0.0 (`scripts/fingerprint_frozen_suites.py`,
  `tests/data/frozen_fingerprints.json`). Portable summaries compare floats with
  a relative tolerance of 1e-4, because the float32 trajectories of time-varying
  interventions differ between macOS arm64 and x86 Linux by about 1e-5.
- Reference rows (effect-scored, with NaiveOLS) for Identifiability 1.2.0
  (`results/reference/v1_2/`) and for the four new suites, with per-cell,
  per-schedule and per-label splits (`results/reference/{observed,
  continuous_irregular, seasonal_trend, wide}/`,
  `results/reference/audit_2026-09/scripts/per_group_baselines.py`), and the
  detection-power analysis on 1.2.0 (gate 3 passed,
  `results/reference/detection_power_2026-10/ident_v1_2.*`).
- Audit scripts for the 2026-10 builds: `identity_checks_2026_10.py` (rows a new
  version inherits, compared bit for bit with their release) and
  `suite_invariants_2026_10.py` (pre-onset agreement, do-value placement,
  effect identity and zeroed arms as pass rates), with their results in
  `results/reference/audit_2026-09/`.
- Release tooling: `scripts/release_2026_10.sh` (offline digest check, Hugging
  Face mirror, Zenodo new version for Identifiability, new Zenodo records for
  the new suites), `upload_zenodo.py --publish`, and `zenodo_update.py` hanging
  a LOCAL version off the newest published record.
- Ground-truth graph metadata, `dotime.graph_meta`. `LaggedGraph` holds an
  episode's lagged causal graph in released column order, with edges
  `(src, dst, lag)` where lag 0 is a same-step edge. It is extracted from a
  sampled `TemporalSCM` or `RegimeSwitchingTemporalSCM` (`from_scm`), from a
  named identifiability structure (`from_structure`) or from its continuous-time
  version (`from_continuous_structure`). An edge counts when the child's
  mechanism reads the parent, so the regime-switching SCMs of the v1.0.0 suites
  get an empty graph with `reads_parents=False`, and their sampled per-regime
  graphs are kept in `regime_edges`. `path_lag` reports whether the intervened
  columns reach a queried column, the smallest summed lag, the fewest hops and
  the direct lags. `load_graph_sidecar` reads the sidecars below.
- `record_graph: true` in a build config adds `metadata["graph"]` (the graph plus
  one `path` entry per query) to every episode that `dotime._build` generates.
  Extraction draws no random numbers, so tensors and all other fields are
  bit-identical with and without it. No frozen config sets it.
- Graph sidecars for the frozen `dot-Generic-100k` and `dot-RegimeSwitch-v1`
  1.0.0: `results/reference/dot-Generic-100k-v1.0.0_graph.jsonl.gz` and
  `results/reference/dot-RegimeSwitch-v1.0.0_graph.jsonl.gz`, one line per
  episode, made by regenerating every episode with `record_graph` and verified
  bit for bit against the released files. A per-lag breakdown of the CPU
  baselines on Generic-100k is in
  `results/reference/audit_2026-09/generic_lag_breakdown.json`.
- Suite schema 2: optional `obs_times` (observation time of each row) and
  `obs_mask` (`True` where `x_obs` is observed) parquet columns, loaded as
  `Episode.obs_times` and `Episode.obs_mask`. `write_suite` writes schema 2 only
  when an episode records times or a mask or holds a non-finite `x_obs` or
  `x_int` value, and then stores `isfinite(x_obs)` as the mask of an episode
  with non-finite `x_obs` values and no mask of its own. Every other suite is
  written as schema 1, byte for byte as before. `read_suite` accepts both
  (`SUPPORTED_SCHEMA_VERSIONS`), the Croissant descriptor of a schema-2 suite
  lists the two fields, `evaluation.realign_episode` permutes `obs_mask` with
  `x_obs`, and episode metadata may hold numpy scalars and arrays.
- Irregular observation grids for continuous suites, opt-in through the
  suite-config keys `schedules` and `record_obs_times`. Episode `idx` uses
  `schedules[idx % len(schedules)]`: `regular` (the unchanged
  `dot-Continuous-v1` call), `jittered` (gaps `dt * (1 + jitter * U)`) or
  `poisson` (`Exp(rate)` gaps truncated to `[0.001, max_gap]`). The irregular
  grids come from a generator of their own (`dotime._observation_grids`) and
  are replayed by the new `ContinuousExtendedPrior(schedule="fixed",
  fixed_times=...)`, so an irregular episode keeps the SCM and intervention of
  the regular episode with the same seed. A config whose Euler sub-steps
  (`num_substeps`) can exceed 1.0 is refused. `metadata["schedule"]` names the
  schedule, and `record_obs_times` stores the grid as `Episode.obs_times`
  (`episode_from_sample(..., record_obs_times=True)`). The query-time encoding
  `"time/span"` resolves rows from `obs_times`
  (`query_time_to_index(..., times=...)`). Suite-config keys reach the episode
  specs through `dotime._build._OPT_IN_SPEC_KEYS`. Released configs set none,
  so their specs and episodes are unchanged.
- `scripts/release_config_continuous_irregular.yaml` defines
  `dot-ContinuousIrregular-v1` 1.0.0: the structures, `T`, episode
  count and suite seed of `dot-Continuous-v1`, one third each on the `regular`,
  `jittered` (`jitter` 0.5, 2 sub-steps) and `poisson` (`rate` 1, `max_gap` 4,
  4 sub-steps) schedules, and `record_obs_times`. Its regular third is the
  released `dot-Continuous-v1` rows with the same index, bit for bit. On 300
  episodes per structure and schedule, no irregular episode exceeds |x| = 10,
  against 3.7% of the regular third. The regular third keeps the single Euler
  step of `dot-Continuous-v1`, so its amplitudes and effects differ from the
  sub-stepped thirds (`results/reference/continuous_irregular/`).
- `dotime.observation`, an observation layer applied after simulation.
  `ObservationModel` pairs a measurement model with a missingness model. The
  measurement adds Gaussian noise at a signal-to-noise ratio relative to each
  column's latent pre-onset variance, censors at pre-onset quantiles and
  quantizes in units of that standard deviation. Missingness is `none`, `mcar`,
  `block` (one contiguous gap per column) or `mnar` (high values only).
  `apply_observation(episode, model, seed)` reads every `x_obs` row and the
  `x_int` rows before the onset with the same draws and mask, so shared-noise
  arms still agree before the onset, while `y_true` and `x_int` from the onset
  on stay latent. Query cells, all-zero (hidden or diverged) columns and one
  pre-onset cell per column are never missing. The draws come from
  `SeedSequence([salt, episode_seed])` and touch no global RNG, so all cells of
  one latent episode share them. Episodes gain `observation`, `obs_cell`,
  `y_obs_latent` and `obs_missing_frac` metadata. `impute_history` and
  `impute_episode` forward-fill missing cells without reading the future.
- Build configs accept an `observation:` section (`latent_per_structure` and
  named `measurement` and `missingness` levels). It expands a suite into the
  cells of the factorial design, cell-major, each observing the same latent
  episodes of the base suite with their base seeds, and adds `obs_cell` and
  `latent_row`. `dotime._build.make_episode` simulates and then observes when a
  spec carries an observation model. Without one it returns the simulation
  unchanged, so the frozen suites regenerate bit-identically.
  `scripts/release_config_observed_v1.yaml` defines `dot-Observed-v1` 1.0.0:
  measurement {none, snr10, snr3} × missingness {none, mcar10,
  block, mnar} on 100 latent episodes of each `dot-Identifiability-v1` v1.2
  structure, 10,800 rows.
- `per_variable_normalize(..., obs_mask=...)` computes the statistics over
  observed cells only and zeroes missing ones, the hook for mask-aware models.
  The default `None` returns the same output as before.
- `TSCMStructure.BOW_GRAPH` (`"bow_graph"`), a structure whose effect is not
  identifiable: hidden U -> A, U -> Y and a causal edge A -> Y. It is
  `unobserved_confounder` plus A -> Y, so it takes over the role the paper gave
  `unobserved_confounder` (non-identifiable by design), which has no A -> Y
  edge and is a null-effect control. U is zeroed in both released arms, and the
  DAG-derived back-door adjustment set is empty. The generator builds it; no
  frozen suite contains it yet.
- `NaiveOLS`, the unadjusted regression baseline: `BackDoorOLS` with an empty
  adjustment set, that is OLS of `Y_t` on `[1, A_t, Y_{t-1}]` over the
  pre-intervention window, evaluated at the do-value and averaged over the
  history. It applies to every structure and to the generic prior, and
  `dotime-eval-reference` runs it right after `BackDoorOLS`. Its slope carries
  the omitted-confounder bias that `BackDoorOLS` removes on the back-door
  structures and that no observed adjustment set removes on `bow_graph`.
  `scripts/release_config_v1_2.yaml` appends
  `bow_graph` at tier 3 as episodes 10800 to 12149. That makes nine structures
  and 12,150 episodes, with every 1.1.0 episode index and seed unchanged. In the
  first 100 `bow_graph` episodes of that config, 61% of the effects reach
  `|effect| >= 0.1` and none is zeroed.
- `evaluate(..., dir_target="effect")` and `--dir-target {level,effect}` on
  `dotime-benchmark` and `dotime-eval-submission`: score direction accuracy on
  the sign of the causal effect `y - y_obs` at the query instead of the sign of
  the interventional level. The level metrics are unchanged. `Results` records
  `dir_target`, and `summary()` states it. The default stays `"level"`, so
  existing calls return the same numbers. It is set in one place,
  `dotime.evaluation.DEFAULT_DIR_TARGET`, which `evaluate()`, `Results`,
  `dotime.qa.target_qa` and the `--dir-target` option of all six evaluators
  (through `add_dir_target_argument`) read, and a test rejects a default
  hard-coded anywhere else. Effect scoring refuses the archived
  `dot-Identifiability-v1` 1.0.0 files, whose `x_obs` is misaligned.
- `dotime-eval-reference` logs and asserts per-arm target statistics (nonzero
  fraction, mean and variance of the observational level, the interventional
  level and their difference) before scoring. It refuses to score a level arm
  that is less than 50% nonzero. The statistics and the suite version are
  recorded in the output JSON.
- Opt-in stability hardening for the generic prior,
  `DoTime(config={"hardening": ...})` (`dotime.hardening`).
  - **`unit_norm_rows`** normalizes each variable's incoming weights to unit L2
    norm.
  - **`spectral_rho`** caps the reduced-form companion spectral radius by scaling
    the lagged weights.
  - **`bounded_square`** swaps the unbounded `x^2` activation for `tanh(x)^2`.

  `dotime.hardening.RECOMMENDED_HARDENING` enables all three. On 300 episodes at
  `N_max=60, K_max=8`, divergence (either arm) falls from 67.3% to 0%, and the
  surviving graphs keep the prior's size distribution: median 27 variables,
  against 7 unhardened. At the default `N_max=10, K_max=3` it falls from 29.6% to
  0.2%. See `results/reference/hardening/`. The option is off by default, and it
  rescales sampled weights without drawing random numbers. The released suites
  are therefore unchanged, and a hardened prior draws the same graphs,
  interventions and noise as an unhardened one with the same seed.
- Release config for the wide generic suite `dot-Wide-v1` 1.0.0,
  `scripts/release_config_wide.yaml`: 10 000 episodes with 12 to 40 variables
  and up to 8 lags, `RECOMMENDED_HARDENING`, shared-noise counterfactual pairs,
  and the prior's hidden variables removed from the released columns. It needs
  new opt-in plumbing, and every default stays byte-identical.
  - **`DoTime(config={"N_min": n})`** sets the smallest number of variables of
    diverse and regime-switching SCMs. The default of 3 draws the same numbers
    as before, and chain SCMs keep 3 to 7 variables.
  - **`DoTime.generate_pair(pair_mode="counterfactual")`** draws one noise
    realisation from a generator derived from the seed and shares it across
    both arms. It draws the same SCM and intervention as the default
    `"interventional"` mode and needs `regime_switching_prob=0`.
  - **Generic suite keys** `prior_config`, `chain_prob`,
    `regime_switching_prob`, `pair_mode`, `latent: drop` and `tier_n_edges`
    configure the prior of a `generic` suite in a release config.
    `latent: drop` removes each hidden `u*` variable that is not intervened on
    before the query is chosen, and records the released and dropped names in
    `metadata["latent"]`. The suite manifest records the keys a suite sets.
  - A suite may set its own `seed`, and `build_manifest.json` records each
    suite's seed.

  - **`query_row: window_end`** queries the intervention window's last step
    instead of the last step of the trajectory (`episode_from_pair(query_row=)`,
    recorded as `metadata["query_row"]`). In these hardened graphs the window
    closes a median 36 steps before the end and the effect decays, so at the
    last step only 13.5% of the queries carry an effect of at least 0.1.

  On the first 200 episodes none diverged, 14.3% of the variables were hidden
  and dropped, and the median counterfactual effect at the query is 0.48, with
  88.5% of the queries at or above 0.1 (see `results/reference/wide/`). A full
  build projects to about 0.4 h on 15 workers.
- `dot-Identifiability-v1` 1.1.0: regenerated with shared-noise counterfactual
  pairing, aligned `x_obs`, hidden variables zeroed, correct `y_causal_effect`,
  resampled divergences (0 zeroed episodes) and a `diverged` flag. Same base seeds,
  new trajectories and targets. Zenodo version record 22673322 (concept DOI
  10.5281/zenodo.20846063), Hugging Face tag `v1.1.0`. 1.0.0 stays loadable with
  `version="1.0.0"`.
- Opt-in seasonal and trend confounding drivers for the named structures
  (`dotime.drivers`). A driven label `"<base>+<kind>_<visibility>"`, such as
  `"back_door+seasonal_hidden"`, adds an exogenous driver D, a sinusoid with
  period `U[12, 48)` or a ramp between -1 and 1 over burn-in plus `T`. D is a
  root with instantaneous edges D -> A and D -> Y and enters both equations
  additively with loadings `±U[0.5, 1)`. It is drawn once per episode and
  shared by both arms, so drivers need `pair_mode="counterfactual"`, and
  `generate_batch` refuses them. An observed D is released at column `N-2`
  with `known_future: true`. A hidden D is zeroed in both arms like U. Each
  episode records `metadata["driver"]`, and `released_driver_series` rebuilds D
  from it. Driver draws come from their own seed stream, so strength 0
  reproduces the base structure bit for bit, and plain labels and the released
  suites are unchanged. `BackDoorOLS` adjusts for `{X, D}` or `{D}` on
  observed-driver labels and predicts the pre-onset mean on hidden ones.
  `scripts/release_config_seasonal_trend.yaml` defines `dot-SeasonalTrend-v1`
  1.0.0, 10 labels of 1,000 episodes with suite seed 20262001. On its first
  100 episodes per label (`results/reference/seasonal_trend/`), effect-sign
  accuracy on the seasonal labels is 0.60 to 0.67 without adjusting for an
  observed D and 0.91 and 0.97 with it. Estimators without D score 0.61 and
  0.67 on the hidden seasonal labels, against 0.92 to 0.96 on the plain
  structures.
- Shared-noise (counterfactual) pairing for the discrete generator:
  `TemporalSCM.freeze_noise` / `clear_noise` and `pair_mode="counterfactual"` on
  `ExtendedDoTime` / `TSCMPrior`. One exogenous-noise realisation is drawn per
  episode and shared by both arms, so they agree exactly before the intervention
  onset and `Y_causal_effect` is a per-episode counterfactual effect. The default
  `pair_mode="interventional"` keeps the v1.0.0 independent-draw path
  byte-identical. `scripts/release_config_v1_1.yaml` builds
  `dot-Identifiability-v1` 1.1.0 with it (plus `stability_retries`).
- `--version` and `--realignment` options on `dotime-eval-tabpfn` and
  `dotime-eval-chronos`. Both evaluators index `x_obs` by canonical column, so on
  the archived `dot-Identifiability-v1` 1.0.0 files they need `--version 1.0.0
  --realignment results/reference/dot-Identifiability-v1.0.0_realignment.jsonl`.
  The released `results/reference/server/tabpfn_intobs_ident.json` and
  `chronos_ident.json` predate these options and read unrealigned 1.0.0 columns.
  Every realigned episode must match its sidecar row (variable count, query
  target and `y_true`), so the 1.0.0 sidecar is refused on 1.1.0, whose `x_obs`
  is already canonical. The result JSON records `suite_version`, `realigned` and
  `realignment_sidecar`.
- `divergence_fallback` on `ExtendedDoTime` and `TemporalInterventionDataLoader`
  selects how `generate_batch` replaces a diverged sample of a named
  `tscm_structure`. `"sequential"`, the default for interventional pairs, keeps
  the per-sample `generate_sample` replacement that released checkpoints were
  trained with, bit-identical. That replacement comes from a different simulator
  (noise added after the activation instead of inside it), ignores `hardening`,
  draws its own intervention time, and 3 to 7 % of replacements are all-zero
  diverged episodes. `"batched"` redraws diverged samples with the batch's own
  `BatchedTSCMSimulator` at the batch's intervention time, and also counts a
  non-finite value or |x| > 10 anywhere in the recorded window as diverged. The
  simulator's 50-step check misses the tail after the last multiple of 50 and
  passed 0.07 to 0.9 % of such samples. For front_door under the OSC hardening
  they inflate `var(Y_true)` by a third. In a fixed-seed scan with batches of 16,
  3.5 to 6.2 % of samples diverge without hardening (45 to 65 % of batches need a
  replacement), and 0.6 to 1.8 % under the OSC hardening. Slots that stay valid,
  and every later batch, are bit-identical to `"sequential"`.
  `BatchedTSCMSimulator.generate_pairs` gains `int_time`, `shared_noise` and
  `check_recorded_window`. All are off by default, which keeps its output
  unchanged.
- `dotime-eval-pfn` reports both `dir_acc_level` and `dir_acc_effect` (pooled and
  per structure) from a single prediction pass, whichever `--dir-target` is
  selected for the headline `dir_acc`.
- `evaluation.query_obs_levels` and a `--dir-target {level,effect}` /
  `--realignment` option on `dotime-eval-reference` and `dotime-eval-pfn`:
  score direction accuracy on the causal effect instead of the interventional
  level (the v1 paper protocol scored levels).
- `dotime._build` flags diverged (zeroed) episodes with a `diverged`
  metadata key (v1.0.0 shipped them unflagged: both arms zeroed in 28.7% of
  Generic-100k and 4.6% of Identifiability, either arm in 30.1% and 4.7%).
- Datasheet erratum section in `docs/benchmarks.md` documenting v1.0.0 field
  semantics, column alignment, and the realignment sidecar.
- Frozen-suite fingerprint test. `tests/test_frozen_fingerprints.py` regenerates
  131 stratified rows of the five released suite versions (`dot-Identifiability-v1`
  1.0.0 and 1.1.0, `dot-RegimeSwitch-v1`, `dot-Continuous-v1` and
  `dot-Generic-100k` 1.0.0) pinned in `tests/data/frozen_fingerprints.json`. They
  cover every structure, regime density, SCM class and intervention kind, the
  zeroed rows of the audit scan and retried 1.1.0 seeds. The test checks that the
  specs rebuilt from the release configs equal the pinned ones and that rows keep
  the 12 v1 columns. A portable summary of each row (shapes, intervention, query,
  RNG-only metadata) must match on every platform. SHA-256 hashes of all 12
  columns must match in the recorded environment, and `DOTIME_FINGERPRINT_EXACT=1`
  or `0` overrides that. `scripts/fingerprint_frozen_suites.py` records them from
  the md5-verified release files (`dotime._fingerprint`) and stops on any
  difference from a release that is not documented: the 1.0.0 `x_obs` erratum
  (verified by realignment), the old `rct_no_confounding` label and metadata keys
  added since the releases. Its `--full` mode regenerated all 9,999
  `dot-Continuous-v1` 1.0.0 rows and all 10,800 `dot-Identifiability-v1` 1.1.0
  rows. Every data column matches the release bit for bit
  (`results/reference/audit_2026-09/frozen_regeneration.json`).
- `dotime.qa`, per-arm target QA. `target_qa(episodes, ...)` and
  `batch_target_qa(batches, ...)` log and assert the nonzero fraction, mean,
  variance, non-finite count and largest magnitude of the observational level, the
  interventional level and the effect at each query, pooled and per structure, and
  return a JSON-able `QAReport`. A failure raises `TargetQAError`, a
  `RuntimeError`. Level arms must be finite, varied and at least 50% nonzero. An
  effect that is scored or trained on must be at least 5% nonzero on the queries
  that can carry one. `is_null_effect` reads the shortest A -> Y lag off each named
  structure's temporal DAG, so `observed_confounder` and `unobserved_confounder` are
  always exempt and `mediator` is exempt at offset 0. Groups under 10 queries are
  reported but not asserted. All five released suite versions pass the defaults
  (`results/reference/audit_2026-09/frozen_target_qa.json`, Identifiability 1.0.0
  with the sidecar's observational level).

### Changed
- **The default direction-accuracy target is `"auto"`**
  (`dotime.evaluation.DEFAULT_DIR_TARGET`, the one switch). It scores the sign
  of the effect, `y - y_obs` at the query, when the two arms of every evaluated
  episode share their noise, and the sign of the interventional level otherwise.
  `check_shared_noise` decides from the episodes themselves: shared-noise arms
  are bit-identical before the onset, independent twins differ there. That
  selects the effect on `dot-Identifiability-v1` 1.1.0 and 1.2.0,
  `dot-Continuous-v1` and the 2026-10 suites, and the level, with a logged
  warning, on the v1.0.0 discrete suites, whose `y_true - y_obs` is not a
  counterfactual effect. **Calls that relied on the old default now score the
  effect on shared-noise suites; pass `dir_target="level"` (`--dir-target
  level`) to reproduce a table published under the v1 protocol.** `evaluate()`,
  `dotime.qa.target_qa` and all six evaluators accept the three modes
  (`DIR_TARGET_MODES`), resolve `auto` once per run and print what they chose.
- Results record the scored target (`dir_target`), the requested mode
  (`dir_target_mode`) and the noise verdict (`pairs_share_noise`), and report
  `dir_acc_level` and, where the arms share their noise or the effect was asked
  for, `dir_acc_effect`, each with `dir_n_valid_*` and `dir_acc_se_*`.
  `Results.summary()` prints both columns.
- `evaluate(..., impute=True, nonfinite="raise")` imputes episodes with missing
  cells through `impute_episode` unless the model sets `mask_aware = True`. A
  finite episode passes through unchanged, so every latent suite scores exactly
  as before. A non-finite prediction now raises an error that names the
  baseline and the episode, where it used to turn every pooled metric into NaN
  silently. `nonfinite="exclude"` leaves such predictions out of the level
  metrics, scores them as wrong directions and reports `n_nonfinite`.
  `dotime-eval-reference` imputes the same way, and the PFN, TabPFN and Chronos
  evaluators refuse episodes with missing cells.
- `query_obs_levels` returns `metadata["y_obs_latent"]` when an episode records
  it, so effect-scored direction accuracy on an observed suite subtracts the
  latent observational level, not a noisy measurement. The
  `direction_accuracy` docstring states its tie rules: a prediction with sign 0,
  or a non-finite one, counts as wrong, and targets with `|target| < eps` are
  excluded.
- Documented that 34.0% of `dot-Continuous-v1` queries are self-queries (query on
  the intervened variable; 33.7% of in-window queries), that the published
  Continuous rows include them, and that in-window ones equal the do-value.
  `Episode.is_self_query`, `--exclude-self-queries`, a per-episode query
  sidecar for the frozen files, and `self_query`/`query_in_window` metadata in
  new builds make the split explicit.
- Documented that the released Identifiability suite (1.0.0 and 1.1.0) queries
  every episode at offset 0, so under shared-noise targets lagged and mediated
  effects are exactly zero at the query for three structures (erratum item 8).
- Documentation and docstrings no longer describe the v1.0.0 discrete suites as
  carrying exact counterfactuals: their two arms are independent noise draws
  (interventional twins). Only the continuous suite, and discrete suites from
  1.1.0 on, share noise across arms.
- The `dev` extra pins `ruff==0.16.7` and `mypy==2.3.1` (was `ruff>=0.4`,
  `mypy>=1.8`) so local runs and CI resolve the same versions. Unpinned, ruff
  0.16 began formatting Python code blocks in Markdown and failed the CI format
  check, which also kept mypy from running.
- `unobserved_confounder` is documented as a null-effect control, not as a
  non-identifiable structure. It has only U→A and U→Y, with no A→Y edge at any
  lag, so its effect is identified and equals zero (`TSCMStructure` docstrings,
  `docs/benchmarks.md`, and the `s9ho_extra` note in
  `results/reference/structure_matched/README.md`, whose numbers are unchanged).
  A test now pins the exactly-zero effect under shared-noise pairing.
- The erratum and v1.1 PFN reference results (`results/reference/erratum/*.json`,
  `results/reference/v1_1/pfn_ident_dual.json`) record their checkpoints as
  `hf://thummd/do-over-time-pfn/<tag>/do_over_time_pfn_best.pt` instead of
  machine-local paths. Only the ten path strings changed. The local and hosted
  checkpoint files have identical SHA-256 hashes. A test now rejects any
  non-Hub checkpoint path under `results/reference/`.
- `build_release.py --stability-retries` help and the `dotime._build` comment
  now say that identifiability episodes are resampled too (when either arm is
  zeroed) and that continuous episodes are not. The comment no longer claims
  that `ExtendedDoTime` retries zeroed episodes internally: its retry only
  rejects NaN or `|x| >= 10`.
- `test_scale_beyond_default_bounds` asserted only shapes, although most
  N_max=60/K_max=8 pairs diverge to all-zero. It now seeds the global torch RNG
  per pair as the release build does, asserts finite output, and requires at
  least one non-diverged pair with N > 10.
- `dot-Continuous-v1` registry description states the actual query protocol
  (uniform over [onset, T-1]); the dead `query_offsets` key was removed from
  `release_config.yaml`.
- Target QA now runs before anything is written, scored or trained, with an
  opt-out. `scripts/build_release.py` checks every arm of each suite, per structure
  and with the effect, after generation and records the report in `manifest.json`
  and `build_manifest.json`. With `--target-qa enforce` (the default) a failing
  suite is not written and the build exits with status 1, `warn` writes it anyway
  and `off` skips the check. `dotime-benchmark`, `dotime-eval-submission`,
  `dotime-eval-pfn`, `dotime-eval-tabpfn` and `dotime-eval-chronos` check the
  evaluated episodes and store `target_qa` in their output JSON
  (`--target-qa {enforce,warn}`). The `target_qa` of `dotime-eval-reference` is now
  a wrapper over `dotime.qa` with the same signature, keys and `RuntimeError`, and
  it also asserts each structure. `TemporalInterventionDataLoader(target_qa=True)`
  checks the raw targets of the first 64 queries of each structure, the effect too
  when `target_key="Y_causal_effect"`, logs through `logging` and raises in the
  consumer, also with prefetch. The checks draw no random numbers, so shards,
  batches and random streams are unchanged.

### Fixed
- `scripts/build_release.py --suite X` seeded a suite by its position in the
  list being built, which for a single suite is always the first. Every suite
  built alone therefore got the first suite's seed (base seed + 1000) instead of
  the seed a full build gives it. The seed now comes from the suite's position
  in the config, or from the suite's own `seed` key when it sets one. Full
  builds keep their seeds, and `build_manifest.json` records each suite's seed.
- `dotime-eval-reference` and `dotime-eval-pfn` always loaded the registry's
  current version, `dot-Identifiability-v1` 1.1.0 since 2026-09-09, and applied
  `--realignment` rows by episode id alone. Passing the 1.0.0 sidecar as
  documented therefore re-permuted the already canonical 1.1.0 `x_obs` of 8,100
  of the 10,800 episodes and scored the effect sign against 1.0.0
  `y_obs_corrected`, without an error. Episodes without a row were scored
  unrealigned, and `dotime-eval-reference` logged the sidecar's size as the
  realigned count. Both evaluators now take `--version` (default `latest`) and
  realign through the same checks as `dotime-eval-tabpfn` and
  `dotime-eval-chronos`: every evaluated episode needs a row whose variable
  count, query target and `y_true` match it, which no 1.1.0 episode passes. The
  result JSON records `suite_version`, `realigned` and `realignment_sidecar`.
  The `results/reference/v1_1/` CPU rows were computed without a sidecar and are
  unaffected.
- Docs build under `-W` (and Read the Docs `fail_on_warning`) and the API
  reference: `docs/conf.py` parsed NumPy sections only, so Google-style
  `Args:`/`Returns:`/`Raises:` sections fell through as raw definition lists,
  and the multi-line entry in `TemporalSCM.freeze_noise` failed the `-W` build.
  napoleon's Google parser is now enabled next to the NumPy one. `freeze_noise`,
  `SuiteMetadata.for_version`, `Episode.is_self_query` and `InterventionSpec`,
  which rendered their sections as literal text, are numpydoc like the rest of
  their modules.
- Python examples in `docs/custom_data.md`, `docs/quickstart.md` and
  `docs/troubleshoot.md` are formatted for ruff 0.16.
- mypy errors in `dotime.reference` (chronos, pfn, reference_table,
  stationarity, tabpfn): type-only fixes, verified to leave every computed value
  unchanged. `DEFAULT_CONFIG` is annotated `dict[str, Any]`. `PFNRef.predict`
  now names the problem when a checkpoint has neither a `quantile_head` nor a
  `bar_head`, instead of failing on `NoneType`.
- `dotime-generate --intervention-source` was listed in `--help` in every
  release but never applied, so each generated file used the prior's own
  intervention values whatever mode was chosen. The flag is no longer listed.
  `prior` is still accepted, and any other value now exits with an error that
  points to `ExtendedDoTime(intervention_source=...)` and
  `TemporalInterventionDataLoader(intervention_source=...)`. Generated files are
  unchanged.
- `ExtendedDoTime` raises a `ValueError` listing the valid modes when
  `intervention_source` is not recognized. An unknown string (a typo such as
  `"observed_normla"`) used to fall through `generate_sample` and behave
  exactly like `"prior"`.
- `ExtendedDoTime` no longer drops variables beyond `n_max` (default 41).
  `pad_to_max_nodes` used to truncate a wider SCM to its first `n_max` columns
  without warning. It now raises a `ValueError`, and a generic prior with
  `n_max_prior > n_max` is rejected at construction. Configurations that fit
  within `n_max` produce bit-identical output.
- `dotime._build` counts a generic or regime pair as diverged when **either** arm
  is all-zero, both for the `diverged` metadata flag and for the
  `stability_retries` resampling gate, as the identifiability branch already did.
  The arms are separate simulations, and pairs with only one arm zeroed were
  shipped with `diverged=False` and never resampled, even in hardened builds. In
  the v1.0.0 files they are 1,377 of 100,000 Generic episodes (682 with only the
  observational arm zeroed, whose nonzero target sits behind an all-zero history,
  and 695 with only the interventional arm zeroed, whose `y_true` is 0) and 7 of
  10,800 Identifiability episodes. The either-arm zeroed fractions are therefore
  30.1% and 4.7%. The 28.7% and 4.6% stated before count only pairs with both arms
  zeroed. RegimeSwitch and Continuous have no zeroed arm. With
  `stability_retries=0` the tensors are unchanged and only the flag value of
  half-diverged episodes changes. `dotime-generate` parquet output now carries the
  same flag.
- `evaluation.query_obs_levels` decoded every fractional `query_time` as
  `index / T`, the Identifiability encoding. `dot-Continuous-v1` stores
  `index / (T - 1)`, its normalized time on the regular grid, so on that suite
  the observational level behind effect-scored direction accuracy was read one
  step after the query in 9,251 of 9,999 episodes (every query at index 100 to
  198). `dotime-eval-chronos` ended its forecast horizon one step late in the
  same episodes. Each registered suite now declares its encoding
  (`SuiteMetadata.query_time_encoding`), the loader resolves the rows of the
  frozen files from it, `episode_from_sample` and `episode_from_pair` record
  `metadata["query_time_idx"]` in new builds (exact on irregular schedules
  too), and every lookup goes through `Episode.query_time_idx`. A declared
  encoding that does not land on whole rows raises. Identifiability,
  RegimeSwitch and Generic lookups are bit-identical, and no generator, RNG
  stream or frozen file changed. Level-scored rows are unaffected, except
  Chronos on Continuous. The `dir_acc_effect` fields of
  `results/reference/erratum/pfn_cont_noself.json` are recomputed:
  `PFN_int` 0.735 to 0.577 and `PFN_obs` 0.738 to 0.564.
- `BackDoorOLS` adjusted for every variable other than the treatment and the
  outcome. On `confounder_mediator` (columns A, X, M, Y) that set included the
  mediator M, a descendant of A. Adjusting for M blocks the causal path
  A -> M -> Y and violates the back-door criterion. The adjustment set is now
  derived from each structure's DAG: the observed variables other than A and Y
  that are not descendants of A. That set is X for `back_door`,
  `observed_confounder` and `confounder_mediator`. Predictions are bit-identical
  on every other structure and on all of `dot-Continuous-v1`, whose queries on
  the treatment or the confounder keep the previous adjustment. On
  `dot-Identifiability-v1` 1.1.0, BackDoorOLS effect-sign accuracy on
  `confounder_mediator` rises from 0.499 to 0.678 (n = 351). Pooled effect sign
  moves from 0.601 to 0.621, level sign from 0.693 to 0.695 and RMSE from 0.582
  to 0.575. The recomputed rows are in
  `results/reference/v1_1/ident_cpu_{level,effect}_backdoor_fix.json`. The
  released v1.1 rows, the v1.0.0 erratum rows and the v1.0.0 Table 3 row
  (`results/reference/ident.json`) were computed with the old adjustment set.
- `ExtendedDoTime.generate_batch` honours `pair_mode="counterfactual"` for named
  structures. The batched simulator now reuses the observational noise draw for
  the interventional arm, so every slot agrees with its twin before the onset. It
  used to return independent-noise twins, apart from replaced diverged samples,
  which were shared-noise counterfactuals from the per-sample simulator.
  Counterfactual batches redraw diverged samples with the batched simulator by
  default, and `divergence_fallback="sequential"` is rejected for them. For a
  fixed seed, observational arms and intervention values are unchanged.
  `TemporalInterventionDataLoader` accepts `pair_mode`. Interventional batches
  are bit-identical.
- Regime-switching SCMs never read their parents. `RegimeSwitchingSCMBuilder`
  renames each regime's nodes to `X0..X{N-1}` but kept the mechanism weights
  under the old names (`x3`, `u1`, `y`), so `TemporalMechanism.forward` matched
  no parent and every variable was its own noise term. There was no lagged or
  cross-variable dependence, and an intervention never reached another variable.
  This covers all of `dot-RegimeSwitch-v1` and the 15,041 regime-switching
  episodes (15.0%) of `dot-Generic-100k` (datasheet erratum). The fix is opt-in,
  `DoTime(config={"regime_canonical_weights": True})`. It re-keys the sampled
  weights (`TemporalMechanism.rename_nodes`) and zeroes any arm whose values
  exceed 500 with a `RuntimeWarning`, as `TemporalSCM` does
  (`RegimeSwitchingTemporalSCM(divergence_threshold=...)`). It draws the same
  random numbers, and the default path stays byte-identical, so the v1.0.0 suites
  still regenerate. With the flag, 64.5% of RegimeSwitch episodes diverge at the
  default prior and 94% at `N_max=60, K_max=8`, so a rebuilt suite needs
  `stability_retries` or hardening (`results/reference/regime_weights/`).
- `ExtendedDoTime.generate_sample`/`generate_batch`: the released (unmasked)
  observational tensor now receives the same canonical column permutation and
  hidden-variable zeroing as `X_int` — v1.0.0 `dot-Identifiability-v1` shipped
  `x_obs` in topological order (misaligned for 6/8 structures) and leaked
  hidden-confounder values.
- `Y_causal_effect`/`Y_obs` are computed from the unmasked observational
  trajectory; the causally-masked tensor is zero at every post-onset query, so
  v1 metadata stored the interventional level instead of the effect. RNG
  streams and all other fixed-seed outputs are bit-identical.
- `dotime-eval-tabpfn` chose its adjustment columns by position. The back-door
  branch adjusted for every column other than the treatment and the outcome.
  On `confounder_mediator` (columns A, X, M, Y) that set includes the mediator
  M, a descendant of A. The front-door branch used the first such column as the
  mediator, which on `front_door` (columns A, U, M, Y) is the hidden confounder
  U, all zeros in 1.1.0 `x_obs`. Both roles are now derived from each
  structure's DAG: the adjustment set is X for the back-door family and the
  mediator is M for `mediator` and `front_door`. TabPFN inputs are unchanged on
  `back_door`, `observed_confounder` and `mediator`. An episode whose column
  count or treatment column contradicts its structure raises `ValueError`, and
  a query of a variable other than the structure's outcome (only
  `dot-Continuous-v1` has them) takes the mean fallback. The released TabPFN
  results were not recomputed: `results/reference/server/tabpfn_ident.json` and
  `tabpfn_intobs_ident.json` (the int-vs-obs comparison) used the old columns on
  120 of their 480 episodes, every `front_door` and `confounder_mediator` one,
  and were computed on the 1.0.0 files, whose `x_obs` is in topological order.
  `tabpfn_generic.json` is unaffected, since no Generic episode reaches an
  adjustment branch.
- `TemporalInterventionDataLoader` no longer hangs when batch generation fails
  on the default prefetch path (`prefetch > 0`). The exception used to kill the
  background thread before it queued the end-of-stream sentinel, leaving the
  consumer blocked in `queue.get()` forever with only a thread traceback on
  stderr. It is now re-raised in the consumer as the same exception object,
  after the batches generated before it, exactly as with `prefetch=0`. A
  consumer that stops early (`break`, `close()`) also releases the producer
  thread instead of leaving it blocked on a full queue. Batches are
  bit-identical for fixed seeds.
- `ExtendedDoTime.generate_batch` raises `NotImplementedError` when a named
  `tscm_structure` is combined with `intervention_source` `observed_discrete`,
  `observed_normal`, `observed_uniform` or the alias `observed`. Batches for a
  named structure come from the vectorized simulator, which implements only
  `prior` and `positivity_aware`, so these modes silently produced prior-sampled
  intervention values. Each diverged sample, regenerated by `generate_sample`, did
  apply the mode, so one batch could mix both semantics.
  `TemporalInterventionDataLoader` runs the same check at construction, because an
  error raised in its prefetch thread would hang the training loop.
  `generate_sample` and the generic prior (`tscm_structure=None`) still support
  every mode. Outputs for `prior` and `positivity_aware` are bit-identical.
- `ExtendedDoTime.generate_batch` with a named `tscm_structure` no longer raises
  `KeyError: 'X_obs_full'` when the first sample of a batch diverges (5 to 10 % of
  batches of 16 in a fixed-seed scan over all eight structures). The replacement
  sample from `generate_sample` carried an `X_obs_full` key that the vectorized
  samples lack, and the collate step takes its keys from the first sample. With
  the default prefetching, `TemporalInterventionDataLoader` turned the error into
  a hang. Batches that did not crash, and all RNG streams, are bit-identical.
- `InterventionSampler` (generic discrete prior) now raises a clear `ValueError`
  when `T < 2 * min_intervention_length` (default: `T < 20`) instead of failing
  inside `torch.randint` with an opaque range error. Only previously-crashing
  calls are affected; the RNG stream of every valid configuration is unchanged.

## [0.1.3] - 2026-08-15

### Fixed
- `ContinuousExtendedPrior.generate_sample`: the query-time sampler bounded the
  query index with `max(onset + 1, T - 1)`, which equals `T` when the intervention
  onset lands on the final observation, so a query index could overrun the
  trajectory (`IndexError`). Bound is now pinned to `T - 1`; draws for every
  onset `< T - 1` are unchanged, so fixed-seed outputs (and the released suites)
  are bit-identical.

### Changed
- Package metadata: `authors` lists the code author only; `CITATION.cff` now
  points its preferred citation at the DoTime paper (arXiv:2607.27263).
- Reference-result JSONs record model checkpoints as Hugging Face Hub paths
  (`hf://thummd/do-over-time-pfn/...`) instead of machine-local paths.

### Added
- `dotime-diagnose-stationarity` (`dotime.reference.stationarity`): measures the
  reduced-form companion spectral radius of sampled generic SCMs directly from
  their weight matrices (no simulation) and compares burn-in moments on
  non-diverged episodes. Backs the scope paragraph of the paper's convergence
  appendix; released output in `results/reference/stationarity_diagnostic.json`.
  `--activations identity` restricts every mechanism to a linear activation --
  the condition under which the companion radius is the exact stability
  criterion rather than an upper bound -- released as
  `results/reference/stationarity_diagnostic_identity.json`. On that condition
  divergence follows rho >= 1 in 96% of cases and never occurs for rho < 1.

### Fixed
- `docs/troubleshoot.md` claimed the SCM divergence rate was "< 1% on the
  released suites". The actual zeroed fraction is 28.7% on `dot-Generic-100k`
  and 4.6% on `dot-Identifiability-v1`, as disclosed in the paper and asserted
  by `tests/test_build_release.py`. The page now states the real rates and
  points at `--stability-retries` for a divergence-free rebuild.
- `stability_retries` is now honoured by the `regime` generator, not only
  `generic`. `scripts/build_release.py --stability-retries` documented both,
  but the regime branch had no retry loop and its episode specs did not carry
  the setting, so a hardened rebuild would have silently left
  `dot-RegimeSwitch-v1` unhardened. (No observable change at present: the
  regime generator's measured divergence rate is 0%.)

## [0.1.2] - 2026-07-20

### Added
- Reference evaluation harness now ships with the package as
  `dotime.reference`, exposed as four console scripts so the published
  reference tables reproduce from a plain `pip install` (they previously lived
  in `scripts/`, which is not part of the wheel):
  `dotime-eval-reference`, `dotime-eval-pfn`, `dotime-eval-tabpfn`,
  `dotime-eval-chronos`. The leaderboard submission path moved the same way:
  `scripts/eval_submission.py` is now `dotime-eval-submission`. The TabPFN and Chronos evaluators need the
  `baselines` extra; their imports are deferred so the package stays
  importable without it.
- `Results` now reports the uncertainty on direction accuracy: `dir_acc_se`
  (binomial standard error, exact because the suites score one query per
  episode) and `dir_n_valid` (queries with a scoreable sign) appear in
  `pooled`, in `per_structure`, in `to_dict()`, and in `summary()`.
- `scripts/build_release.py --stability-retries R` overrides the per-suite
  `stability_retries`, deterministically resampling numerically diverged
  episodes instead of releasing them as all-zero. The override is folded into
  the recorded `config_hash`, so a hardened rebuild is never mistaken for the
  frozen v1 suites.

### Changed
- Renamed the `rct_no_confounding` identification structure to `bi_variate`.
  The old string still loads: `TSCMStructure("rct_no_confounding")` resolves to
  `BI_VARIATE`, and episodes from the released v1 suites are relabeled at read
  time.
- Removed the review-policy sentence from the leaderboard submission docs.

### Added
- Docs: "Evaluating on Your Own Data" page covering the Do-Over-Time-PFN
  inference path (`Episode` construction, the `DoOverTimePFN` baseline, and
  `evaluate` over a custom suite).

## [0.1.1] - 2026-06-26

### Changed
- Removed forward-looking references to an unpublished paper from the package
  description, documentation, and dataset metadata.

## [0.1.0] - 2026-06-26

### Added
- Initial `src/` package layout consolidating the DoTime base prior
  (from the TSALM workshop code), the Do-Over-Time-PFN extended prior and
  dataloaders, and the continuous-time / fine-grid generation.
- Reimplemented the small `Do-PFN-prior` sampling/graph/mechanism surface as
  first-class, attributed modules (no git submodule required).
- First public release.

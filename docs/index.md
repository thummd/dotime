# DoTime

**A synthetic benchmark generator for interventional and counterfactual time series.**

`dotime` samples multivariate temporal structural causal models (SCMs),
applies interventions, and produces paired observational / interventional
trajectories with exact counterfactual targets. It ships eight frozen evaluation
suites, reference baselines, and an evaluation harness.

```{toctree}
:maxdepth: 2
:caption: Getting started

quickstart
benchmarks
custom_data
leaderboard
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
troubleshoot
```

## Install

```bash
pip install dotime                  # core generator (CPU)
pip install 'dotime[hf,evaluation]' # plus loading and scoring the frozen suites
pip install 'dotime[baselines]'     # classical / Bayesian baselines
pip install 'dotime[models]'        # the Do-Over-Time-PFN model
pip install 'dotime[all]'           # the chamber, baselines and evaluation extras
```

`load_benchmark` needs two extras, `hf` for the download and `evaluation` for the parquet
files. The extra `all` holds neither `hf` nor `models`.

## Quickstart

```python
from dotime import DoTime

prior = DoTime(seed=42)
X_obs, X_int, intervention, scm = prior.generate_pair(T=100)
```

See {doc}`quickstart` for the benchmark-loading and evaluation walkthrough.

## Indices

- {ref}`genindex`
- {ref}`modindex`

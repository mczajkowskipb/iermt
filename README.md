# iERMT: incremental evolutionary relational multi-test decision tree

iERMT updates a small, readable decision tree when new patients or cohorts arrive. Each internal node combines the votes of 1, 3 or 5 comparisons of two features measured in the same sample, for example `CA12 > PLOD1`. An evolutionary algorithm searches for complete trees. Between updates it keeps a population of trees, decayed statistics of feature pairs and at most 64 earlier samples, stored as ranks.

This repository contains the software, the scripts of all experiments and the results of the single runs reported in

> M. Czajkowski, K. Jurczuk, M. Kretowski. *Incremental Evolutionary Relational Multi-Test Decision Tree for Biomedical Data Classification.* Submitted, 2026.

## Installation

Python 3.10 or later:

```sh
python -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.lock     # versions used in the article
python -m pip install --no-deps .
python -m pytest -q                            # optional, a few minutes
```

## Quick start

```python
from iermt import IERMTStream

model = IERMTStream(mode="persistent_replay", random_state=42001)
for X_block, y_block, patients in blocks:                 # patients: identifier of the patient of each sample
    model.partial_fit(X_block, y_block, groups=patients)
    print(model.export_rules())
y_new = model.predict(X_new)
```

The first block selects the features (ANOVA, at most 400) and must contain every class. The defaults are the settings of the article; one update takes about ten seconds on one core. For a quick look use `max_generations=30, patience=None, population=20`. `IERMTClassifier` trains a tree in one batch (`fit`, `predict`).

Examples on public or synthetic data: `examples/batch_wine.py`, `examples/incremental_updates.py`, `examples/transfer_between_cohorts.py`.
Command line: `iermt fit block1.csv model.joblib --target y --group patient`, then `iermt update`, `iermt predict` and `iermt rules`. Model files are pickles; open only your own.

## Memory levels

| Level | Kept between updates | Mode of `IERMTStream` | `level` in `iermt.transfer` |
|---|---|---|---|
| L0 | feature panel | `cold` with `learner_options=dict(carry_pairs=False)` | `none` |
| L1 | + the deployed tree | `pop_only` | `tree` |
| L2 | + the whole population | `pop_only` | `population` |
| L3 | + pair statistics and past fitness | `persistent` | `population_pairs` |
| L4 | + up to 64 stored samples (complete iERMT) | `persistent_replay` | `full` |

`iermt.transfer.export_state` and `import_state` write and read exactly what a level allows, so that a tree can be updated at another site. The file of level L4 contains ranks and labels of single samples and the files of all levels contain feature names. No formal privacy analysis was made; treat them according to your data-protection rules.

## Results of the article

`results/` holds one row per run, without data or predictions of single patients. All result tables are recomputed from these files:

```sh
python reproduce/tables.py          # writes results/tables/*.csv
```

| Article | File in `results/tables/` |
|---|---|
| Table 3, Table S4 | `streams_levels.csv`, `streams_levels_differences*.csv` |
| Table 4, Tables S11 and S12 | `cohorts.csv`, `cohorts_measures.csv`, `cohorts_50_patients.csv`, `cohorts_20_patients.csv` |
| Table 5 | `streams_external.csv`, `streams_external_differences.csv` |
| Table S5 | `ablation.csv` |
| Table S6 | `cohorts_external.csv` |
| Table S9 | `cohorts_first_analysis.csv` |
| Table S10 (balanced accuracy) | `batch_emttree.csv` |
| Section S4 | `ktsp.csv`, `streams_penalty.csv`, `streams_time.csv` |

Intervals and p-values depend on random draws and can differ from the article in the last digit. The trees of the case studies are in `results/case_study_trees.csv`. The columns are described in `results/README.md`.

## Running the experiments

The datasets are public but are not redistributed here. `data/README.md` explains how to prepare them.

| Experiment | Script |
|---|---|
| Memory levels on 108 streams | `benchmarks/streams.py` |
| External methods on the streams | `benchmarks/streams_external.py`, `benchmarks/hat_settings.py` |
| Ablation, penalty on changes | `benchmarks/streams_ablation.py`, `benchmarks/streams_penalty.py` |
| Six cohort scenarios | `benchmarks/cohorts_run.py`, `benchmarks/cohorts_few_patients.py` |
| External methods in the cohort scenarios | `benchmarks/cohorts_external.py`, `benchmarks/cohorts_external_standardised.py` |
| k-TSP (own implementation of Tan et al., 2005) | `benchmarks/ktsp_run.py` |
| iERMT in batch training | `benchmarks/batch.py` |

```sh
python benchmarks/streams.py --roster data/roster_full.csv --partitions PARTITIONS_DIR --out OUT_DIR --workers 24
python benchmarks/cohorts_run.py --scenarios data/scenarios.csv --cohorts COHORT_DIR --out OUT_DIR --workers 24
```

**Exact reproduction.** When several feature pairs have the same score, the order in which NumPy returns them depends on the vector instructions of the processor, so the same seed can give a different tree on another machine. This acts like a change of the random seed. The runs of the article were computed on a processor on which NumPy does not use vectorised sorting. To repeat them exactly, set this variable before starting Python and use the versions of `requirements.lock`:

```sh
export NPY_DISABLE_CPU_FEATURES="AVX2,FMA3,AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL"
```

Every script explains its options with `--help`. In the scripts `Frozen` is the frozen tree and `Refit` the cumulative refit; the partitions of random arrival are called `IID` and those of the drift scenario `PC1`. A complete sequence of updates takes about 40 s of processor time, the whole stream experiment about 200 processor hours. EMTTree+RX is an earlier program of the authors and is not part of this repository; only its results in the comparison are included.

## Licence

MIT, see `LICENSE`. The datasets remain under the terms of their sources.

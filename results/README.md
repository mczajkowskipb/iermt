# Results of the single runs

No data or predictions of single patients are included. Balanced accuracy and shares are given as fractions (0.01 = one percentage point).

| File | One row per | Used for |
|---|---|---|
| `runs_streams.csv.gz` | dataset, split, order of arrival, method, seed | Tables 3 and 5, S4, Section S4 |
| `runs_ablation.csv` | the same, 12 datasets | Table S5 |
| `runs_hat_settings.csv.gz` | the same, with grace period and split confidence of HAT | Section S4 |
| `runs_cohorts.csv` | setting, scenario, order of cohorts, method, seed | Table 4, S6, S9, S11, S12 |
| `batch_emttree.csv` | dataset and setting of EMTTree+RX | Table S10 |
| `case_study_trees.csv` | tree of the case studies | Section 6 |
| `tables/` | written by `reproduce/tables.py` | |

**Columns.** `stage`: `pilot` (one split of 31 datasets) or `study` (all other runs, reported in the article). `ba`: balanced accuracy after the last update, mean over the test parts of all blocks or cohorts seen; `ba_newest`, `ba_earlier`, `ba_unused`: the same for the newest block or cohort, the earlier ones and the cohort never used for training. `changed`, `harmful`, `repaired`: share of earlier test samples whose prediction changed, became wrong or became correct in an update (streams: mean over the updates; cohorts: last update, earlier cohorts). `pairs_kept`, `root_kept`: share of the relations of the tree, and of the root tests, that survive an update. `forgetting`: change of balanced accuracy on the earlier cohorts caused by the last update. `cpu_seconds`: processor time of the whole sequence.

**Methods.** `Frozen`, `L0` to `L4` (`L4` is the complete iERMT), `Refit` (cumulative refit), `L0_own_panel` (new search that selects its own features), `L1_penalty` (penalty on changing the received tree), `HAT`, `VFDT`, `EFDT` (`_g10`: short grace period), `ARF`, `Online` (logistic regression), `CARTnewest`, `CARTall`, `KTSP_new_*` and `KTSP_all_*` (k-TSP trained on the newest patients or refitted on all data; number of pairs chosen by cross-validation, nine or one).

**Setting (cohorts).** `all`: all training patients; `50`, `20`: at most so many new patients per cohort; `all, standardised`: values standardised within each cohort; `first analysis`: prostate and kidney scenarios before the corrections described in Supplementary Section S6.

**Trees.** `Colorectal A` is the update with GSE44861, `Colorectal B` the update with TCGA-COAD. The number of a node is given in square brackets (0 is the root). Leaves are given in round brackets with the numbers of training samples of class 0 / class 1.

# Data

The datasets are public but are not redistributed. This folder contains their description and the scripts that turn files you download into the input of the experiments. Respect the terms of use of each source (GEO, CuMiDa, GDC/TCGA, OpenML, MetaboLights, Microbiome Learning Repo, UCI). Arrays with patient data (`*.npz`, `*.npy`) are ignored by `.gitignore`; keep them out of version control.

## Streams

`datasets.csv` lists the 108 datasets: source, accession, type, classes, number of features, samples and patients. `roster_full.csv` lists all runs of the study (dataset, split, order of arrival, seed), `roster_pilot.csv` those of the pilot.

Prepare one CSV file per dataset, named `<dataset>.csv`, with a column `target` (class), a column `group` (patient) and one numeric column per feature. Then

```sh
python data/make_partitions.py DATASET.csv PARTITIONS_DIR --blocks 4 --split-seeds 42201 42202 42203
```

writes the partitions of random arrival (`IID`) and drift (`PC1`). Use `--blocks 3` for datasets that are too small for four blocks. `--batch` writes the split of the batch comparison.

## Cohort scenarios

`scenarios.csv` defines the six scenarios and `cohorts.csv` their 18 cohorts.

1. Download the processed expression matrix and the sample annotation of every accession of a scenario: GEO series matrices (`GSExxxxx`; for example with GEOquery or the series-matrix text file) and, for the TCGA cohorts, the open-access gene-level RNA-seq data from the GDC (the study used the HiSeq RNASeqV2-style gene expression values, log2-like scale; tumour = 1, solid-tissue normal = 0).
2. Define the label as in the `endpoint` column of `scenarios.csv`, which states which class is `y=1` (for example tumour = 1 and normal = 0; adenocarcinoma = 1 versus squamous = 0 in `LUNG_AC_vs_SCC`; ER-positive = 1 in `BRCA_ER`). Check the direction yourself against the sample annotation: a reversed label silently changes the endpoint.
3. Map probes to gene symbols (platform annotation of your choice, one column per symbol; several probes per symbol are collapsed by you, for example by the highest mean) and write one file per cohort, `EXPRESSION_DIR/<accession>.csv`, with the columns `label` (0/1), `patient` (identifier; rows of one patient share it) and one numeric column per gene symbol. Missing values stay empty.
4. Build the arrays:

```sh
python data/build_cohort_npz.py --input EXPRESSION_DIR --out COHORT_DIR
python benchmarks/cohorts_run.py --scenarios data/scenarios.csv --cohorts COHORT_DIR --out OUT_DIR --workers 4
```

The script intersects the gene symbols of the cohorts of every scenario, sorts them, and writes `COHORT_DIR/<scenario>/genes.npy` and `<accession>.npz` (`x` float32 with NaN kept, `y` int8, `groups`). The number of shared genes depends on your annotation; the script prints it next to the number in `scenarios.csv`. Different preprocessing or annotation gives different numbers, so exact agreement with the article is not expected unless the processing is identical.

Paired or repeated specimens must share a `patient` value; the cohort splits are at the patient level and never put one patient on both sides.

Notes for exact agreement:

* GSE6919: identify the patients by the numbers in the GEO sample titles (68 patients, 56 with a tumour and a normal sample).
* `LUNG_TvN`: the list of shared genes was built from four cohorts, including GSE27262 and GSE87340, which were then left out because they have fewer than 40 patients.

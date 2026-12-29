#!/usr/bin/env python3
"""Build the cross-cohort arrays of the transfer experiment from expression matrices that you downloaded yourself.

    python data/build_cohort_npz.py --input EXPRESSION_DIR --out COHORT_DIR [--scenarios data/scenarios.csv] [--only CRC_TvN ...]

EXPRESSION_DIR holds one file per cohort, named ``<accession>.csv`` (or ``.csv.gz``), accessions as in data/scenarios.csv
(for example ``GSE44076.csv`` or ``TCGA_COAD.csv``). Format of such a file: one row per sample (or per specimen);

* ``label``   0 or 1; 1 is the positive class of the scenario endpoint (see the ``endpoint`` column of data/scenarios.csv, for example
              tumour = 1, normal = 0);
* ``patient`` any string or number; rows of the same patient share it (paired tumour/normal specimens, repeated samples), so the
              cohort splits keep a patient on one side;
* all other columns: one numeric column per gene SYMBOL (log-scale expression as you normalised it; missing values stay empty/NaN).
  A symbol must appear once: collapse several probes per symbol yourself (for example the probe of highest mean) and say how in your records.

For every scenario the script intersects the gene symbols of all its cohorts, sorts them, and writes
``COHORT_DIR/<scenario_id>/genes.npy`` (str array) and ``COHORT_DIR/<scenario_id>/<accession>.npz`` with ``x`` (float32 [n, G], NaN kept),
``y`` (int8) and ``groups`` (int patient index) - the input of benchmarks/cohorts_run.py. The arrays are patient-level data: keep them
out of version control (``*.npz`` is git-ignored) and respect the terms of use of the sources. No data are included in this repository.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def read_cohort(path):
    df = pd.read_csv(path)
    for col in ("label", "patient"):
        if col not in df.columns:
            raise ValueError(f"{path}: missing column '{col}'")
    genes = [c for c in df.columns if c not in ("label", "patient")]
    if len(set(genes)) != len(genes) or any(g.endswith(".1") and g[:-2] in genes for g in genes):
        raise ValueError(f"{path}: duplicated gene symbols; collapse probes per symbol first")
    y = df["label"].to_numpy()
    if not set(np.unique(y)) <= {0, 1} or len(np.unique(y)) != 2:
        raise ValueError(f"{path}: label must contain 0 and 1 only")
    x = df[genes].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
    groups = pd.factorize(df["patient"].astype(str))[0].astype(np.int64)
    return genes, x, y.astype(np.int8), groups


def build(scenarios, input_dir, out_dir, only=None):
    summary = []
    for _, r in pd.read_csv(scenarios).iterrows():
        if only and r.scenario_id not in only:
            continue
        cohorts = [c for c in str(r.cohorts).split(";") if c]
        data = {}
        for c in cohorts:
            f = next((p for p in (Path(input_dir) / f"{c}.csv", Path(input_dir) / f"{c}.csv.gz") if p.exists()), None)
            if f is None:
                raise FileNotFoundError(f"scenario {r.scenario_id}: no expression file for cohort {c} in {input_dir}")
            data[c] = read_cohort(f)
        common = sorted(set.intersection(*(set(v[0]) for v in data.values())))
        if len(common) < 1000:
            raise ValueError(f"scenario {r.scenario_id}: only {len(common)} shared gene symbols")
        d = Path(out_dir) / r.scenario_id
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "genes.npy", np.array(common))
        for c, (genes, x, y, groups) in data.items():
            idx = [genes.index(g) for g in common]
            np.savez(d / f"{c}.npz", x=x[:, idx], y=y, groups=groups)
        summary.append((r.scenario_id, len(cohorts), len(common), r.shared_genes))
        print(f"{r.scenario_id}: {len(cohorts)} cohorts, {len(common)} shared genes (reference table: {r.shared_genes})")
    return summary


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--input", required=True, type=Path)
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--scenarios", type=Path, default=Path(__file__).with_name("scenarios.csv"))
    a.add_argument("--only", nargs="*")
    o = a.parse_args()
    build(o.scenarios, o.input, o.out, o.only)

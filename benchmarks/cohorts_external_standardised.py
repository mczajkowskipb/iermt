#!/usr/bin/env python3
"""Cross-cohort experiment, labelled sensitivity: value-based comparators on LABEL-FREE per-cohort standardised features.

Reuses cohorts_external (River arms HAT, VFDT, EFDT, *_g10, ARF, Online) and the reference arms CARTnewest / CARTcumulative WITHOUT modifying
cohorts_run, cohorts_external or common. The only change relative to the unharmonised comparator run: cohorts_run.load_cohort is
wrapped so that the feature matrix of every cohort is standardised gene-wise (non-finite-aware mean and std over ALL rows of that cohort, features only, no
labels; std 0 -> 1; NaN/inf kept) before the patient-level split, the panel screening (first cohort of the order, adaptation pool) and any learning. The
statistics therefore include the rows of the assessment pool (features only); assessment patients never reach any update. Frozen order set, seeds
42001-42005, row permutation inside adaptation pools, panel/median logic and evaluation keys are unchanged. Arm names in result records and job ids carry the
suffix '_z'. Relational arms and k-TSP are not part of this run (rank / within-patient methods).

    python benchmarks/cohorts_external_standardised.py --scenarios data/scenarios.csv --cohorts COHORT_DIR --out OUT_DIR --workers 12
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cohorts_run as rx  # noqa: E402
import cohorts_external as cm  # noqa: E402  (registers the CmpArm arms in cohorts_run.make_arm / REFS)
from common import run_pool  # noqa: E402

Z_ARMS = cm.CMP_ARMS + ["CARTnewest", "CARTcumulative"]
SUFFIX = "_z"


def standardise(x):
    """Gene-wise (column) standardisation of one cohort's feature matrix; statistics over all finite entries of all rows, no labels.
    std 0 (or undefined) -> 1; mean undefined (no finite value) -> 0; non-finite entries are preserved."""
    x = np.asarray(x)
    xf = x.astype(np.float64)
    ok = np.isfinite(xf)
    n = ok.sum(0)
    xz = np.where(ok, xf, 0.0)
    mu = np.where(n > 0, xz.sum(0) / np.maximum(n, 1), 0.0)
    var = np.where(n > 0, (np.where(ok, xf - mu, 0.0) ** 2).sum(0) / np.maximum(n, 1), 0.0)
    sd = np.sqrt(var)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    return ((xf - mu) / sd).astype(x.dtype if x.dtype.kind == "f" else np.float32)


_orig_load = rx.load_cohort


def load_cohort_z(root, scenario, cohort, cohorts=None):
    x, y, g = _orig_load(root, scenario, cohort, cohorts)
    return standardise(x), y, g          # standardise sees x only: y and g are passed through untouched


def install():
    """Route cohorts_run.run through the standardising loader (cohorts_run.run resolves load_cohort in its own module namespace)."""
    rx.load_cohort = load_cohort_z


def uninstall():
    rx.load_cohort = _orig_load


def run(job):
    install()
    r = rx.run(job)
    r["arm"] = r["arm"] + SUFFIX
    return r


def build_z_jobs(a):
    jobs = rx.build_jobs(a)
    for j in jobs:
        j["job_id"] = j["job_id"] + SUFFIX
        j["extension"] = "comparators_standardised"
        j["harmonised"] = "per_cohort_label_free_zscore"
    return jobs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenarios", required=True); p.add_argument("--cohorts", required=True); p.add_argument("--out", required=True)
    p.add_argument("--arms", nargs="+", default=Z_ARMS, choices=Z_ARMS)
    p.add_argument("--seeds", type=int, nargs="+", default=[42001, 42002, 42003, 42004, 42005]); p.add_argument("--workers", type=int, default=12)
    p.add_argument("--policy", default=str(Path(__file__).resolve().parents[1] / "configs" / "cohort_scenarios.json"))
    p.add_argument("--only", nargs="*")
    p.add_argument("--count-only", action="store_true")
    a = p.parse_args(); a.options = {}
    install()
    jobs = build_z_jobs(a)
    if a.count_only:
        print(len(jobs)); sys.exit(0)
    sys.exit(1 if run_pool(jobs, run, a.out, a.workers, "cross-cmp-std") else 0)

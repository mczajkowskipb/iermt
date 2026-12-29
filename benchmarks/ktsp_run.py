#!/usr/bin/env python3
"""k-TSP on the streams and in the cohort scenarios (Supplementary Section S4).

k-TSP cannot be updated, so it is trained either on the newest patients ("new") or refitted on all data seen so far ("all").
The number of pairs k is chosen by leave-one-patient-out cross-validation ("cv"), or fixed to nine ("k9") or one ("k1", TSP).

    python benchmarks/ktsp_run.py streams --partitions PARTITIONS_DIR --out OUT_DIR --workers 8
    python benchmarks/ktsp_run.py cohorts --cohorts COHORT_DIR --out OUT_DIR --workers 8
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
import cohorts_run as rx  # noqa: E402
from common import run_pool  # noqa: E402
from ktsp import KTSPTan  # noqa: E402
from streams import load  # noqa: E402
from iermt.metrics import balanced_accuracy  # noqa: E402

VARIANTS = ("cv", "k9", "k1")
ARMS = [f"KTSP_{form}_{v}" for form in ("new", "all") for v in VARIANTS]


class KTSPArm:
    """k-TSP with the interface of the other methods."""

    def __init__(self, arm, seed=None):
        _, self.form, self.variant = arm.split("_")
        self.seen, self.prev = [], None

    def update(self, x, y, g):
        tic = time.process_time()
        self.seen = [(x, y, g)] if self.form == "new" else self.seen + [(x, y, g)]
        self.m = KTSPTan().fit(*(np.concatenate(z) for z in zip(*self.seen)))
        self.k = {"cv": self.m.k, "k9": 9, "k1": 1}[self.variant] or 1
        return dict(k=int(self.k), cpu_update=time.process_time() - tic)

    def predict(self, x):
        return self.m.predict_all(x)[:, self.k - 1]

    def structure(self):
        return None

    relations = structure

    def n_internal(self):
        return 0

    def inputs(self):
        return 2 * self.k


def run_stream(job):
    train, probes = load(job["path"])
    arm, history, start = KTSPArm(job["arm"]), [], time.process_time()
    for k, (x, y, g) in enumerate(train):
        info = arm.update(x, y, g)
        ba = [balanced_accuracy(p[1], arm.predict(p[0]), p[2]) for p in probes[: k + 1]]
        history.append(dict(update=k, seen_ba=float(np.mean(ba)), current_ba=float(ba[-1]), k=info["k"]))
    task, split, schedule = Path(job["path"]).stem.rsplit("__", 2)
    return dict(job_id=job["job_id"], task=task, split=int(split), schedule=schedule, arm=job["arm"], cpu_seconds=time.process_time() - start, history=history)


rx.REFS = list(rx.REFS) + ARMS
_make = rx.make_arm
rx.make_arm = lambda arm, *a, **k: KTSPArm(arm) if arm in ARMS else _make(arm, *a, **k)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["streams", "cohorts"]); p.add_argument("--out", required=True)
    p.add_argument("--partitions"); p.add_argument("--cohorts"); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    p.add_argument("--seeds", type=int, nargs="+", default=[42001, 42002, 42003, 42004, 42005])
    p.add_argument("--scenarios", default=str(ROOT / "data" / "scenarios.csv")); p.add_argument("--policy", default=str(ROOT / "configs" / "cohort_scenarios.json"))
    p.add_argument("--only", nargs="*")
    a = p.parse_args(); a.options = {}
    if a.mode == "streams":
        jobs = [dict(job_id=f"{f.stem}__{arm}", path=str(f), arm=arm) for f in sorted(Path(a.partitions).glob("*.npz"))
                if len(np.unique(np.load(f)["y"])) == 2 for arm in a.arms]
        sys.exit(1 if run_pool(jobs, run_stream, a.out, a.workers, "k-TSP streams") else 0)
    sys.exit(1 if run_pool(rx.build_jobs(a), rx.run, a.out, a.workers, "k-TSP cohorts") else 0)

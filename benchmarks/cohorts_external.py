#!/usr/bin/env python3
"""Cross-cohort experiment, labelled extension: published instance-incremental comparators on the frozen scenarios/orders/seeds/split.

Wraps cohorts_run WITHOUT modifying it: registers the arms HAT, VFDT, EFDT (River 0.22.0, grace 200, delta 1e-7), HAT_g10, VFDT_g10, EFDT_g10
(grace 10, delta 1e-2), ARF (adaptive random forest, 10 trees) and Online (SGD logistic regression, StandardScaler fitted on the first update),
and runs cohorts_run.run unchanged: same order policy (original cohorts_run.orders), same patient-level 60/40
split, same panel (400 genes screened on the first cohort's adaptation pool, median imputation; the arms receive the projected matrix like the
CART/kTSP references), same assessment pools and metrics. Each arm keeps its own incremental state across cohorts (River models are never reset)
and is updated by learn_one over the rows of the adaptation pool of each incoming cohort (rows permuted with a seeded RNG, as the stream partitions
permute rows within blocks, because several cohort files are class-sorted). Assessment patients are never passed to learn_one.
Value-based learners are not harmonised across cohorts (no per-cohort re-scaling beyond the common panel/median map).

    python benchmarks/cohorts_external.py --scenarios data/scenarios.csv --cohorts COHORT_DIR --out OUT_DIR --workers 4
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cohorts_run as rx  # noqa: E402
from common import RefArm, run_pool  # noqa: E402

# arm -> (kind, grace, delta)
CMP = {
    "HAT": ("HAT", 200, 1e-7), "VFDT": ("VFDT", 200, 1e-7), "EFDT": ("EFDT", 200, 1e-7),
    "HAT_g10": ("HAT", 10, 1e-2), "VFDT_g10": ("VFDT", 10, 1e-2), "EFDT_g10": ("EFDT", 10, 1e-2),
    "ARF": ("ARF", None, None), "Online": ("Online", None, None),
}
CMP_ARMS = list(CMP)


class CmpArm:
    """RefArm-compatible adapter (update / predict / structure / relations / n_internal / inputs)."""

    def __init__(self, arm, seed):
        self.arm, self.seed = arm, int(seed)
        self.kind, grace, delta = CMP[arm]
        self.prev = None          # no structure-continuity for these arms
        self.k = 0
        if self.kind in ("HAT", "VFDT", "EFDT"):
            from river import tree
            cls = {"HAT": tree.HoeffdingAdaptiveTreeClassifier, "VFDT": tree.HoeffdingTreeClassifier,
                   "EFDT": tree.ExtremelyFastDecisionTreeClassifier}[self.kind]
            self.m = cls(grace_period=grace, delta=delta, **({"seed": self.seed} if self.kind == "HAT" else {}))
        elif self.kind == "ARF":
            from river import forest
            self.m = forest.ARFClassifier(seed=self.seed, n_models=10)
        else:
            from sklearn.linear_model import SGDClassifier
            self.m = SGDClassifier(loss="log_loss", alpha=1e-4, random_state=self.seed, shuffle=False)
        self.scale = None

    def update(self, x, y, g):
        tic = time.process_time()
        x, y = np.asarray(x), np.asarray(y).astype(int)
        order = np.random.default_rng([self.seed, self.k, len(y)]).permutation(len(y))
        x, y = x[order], y[order]
        if self.kind == "Online":
            from sklearn.preprocessing import StandardScaler
            if self.scale is None:
                self.scale = StandardScaler().fit(x)
                self.classes = np.unique(y)
            self.m.partial_fit(self.scale.transform(x), y, classes=self.classes)
        else:
            for r, c in zip(x.tolist(), y.tolist()):
                self.m.learn_one(dict(enumerate(r)), c)
        self.k += 1
        cpu = time.process_time() - tic
        return dict(cpu_update=cpu, cpu_boundary=0.0, ind_evals=0, distinct_evals=0, gens=0,
                    state_bytes=len(pickle.dumps(self.m, protocol=pickle.HIGHEST_PROTOCOL)),   # pickled deployed model, not a declared transfer state
                    warm_filled=0, warm_fallback=0, updated=True)

    def predict(self, x):
        if self.kind == "Online":
            return np.asarray(self.m.predict(self.scale.transform(x))).astype(int)
        return np.array([int(self.m.predict_one(dict(enumerate(r))) or 0) for r in np.asarray(x).tolist()], dtype=int)

    def structure(self):
        return None

    def relations(self):
        return None

    def n_internal(self):
        return int(self.m.n_branches) if self.kind in ("HAT", "VFDT", "EFDT") else None   # ARF / linear: not defined

    def inputs(self):
        return None


_orig_make = rx.make_arm


def make_arm_cmp(arm, seed, options=None, cumulative_fixed_panel=False, names=None):
    return CmpArm(arm, seed) if arm in CMP else _orig_make(arm, seed, options, cumulative_fixed_panel, names)


# cohorts_run.run resolves make_arm / REFS in its own module namespace: arms in REFS receive the panel-projected, median-imputed matrix
rx.make_arm = make_arm_cmp
rx.REFS = list(rx.REFS) + CMP_ARMS


def run(job):
    return rx.run(job)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenarios", required=True); p.add_argument("--cohorts", required=True); p.add_argument("--out", required=True)
    p.add_argument("--arms", nargs="+", default=CMP_ARMS, choices=CMP_ARMS)
    p.add_argument("--seeds", type=int, nargs="+", default=[42001, 42002, 42003, 42004, 42005]); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--policy", default=str(Path(__file__).resolve().parents[1] / "configs" / "cohort_scenarios.json"))
    p.add_argument("--only", nargs="*")
    p.add_argument("--count-only", action="store_true")
    a = p.parse_args(); a.options = {}
    jobs = rx.build_jobs(a)
    for j in jobs:
        j["extension"] = "comparators"
    if a.count_only:
        print(len(jobs)); sys.exit(0)
    sys.exit(1 if run_pool(jobs, run, a.out, a.workers, "cross-cmp") else 0)

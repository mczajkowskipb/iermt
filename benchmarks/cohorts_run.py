#!/usr/bin/env python3
"""Cross-cohort experiment: sequential adaptation across independent cohorts, source-data-free for arms Frozen..L4.

Input: --scenarios data/scenarios.csv (columns scenario_id, domain, endpoint, cohorts [semicolon list], ...) and
--cohorts COHORT_DIR with <scenario_id>/<cohort_id>.npz (x float32 [n, G] in the scenario's common gene order, y int8,
groups int patient ids) and <scenario_id>/genes.npy (build them with data/build_cohort_npz.py). Patient-level data: never commit or share them.

Design per job (scenario, order, split seed, arm, model seed):
  * every cohort is split at the patient level, class-stratified, 60% adaptation pool / 40% assessment pool (seeded; the same split for all
    arms and orders; assessment patients are never used for screening, adaptation or tuning);
  * the feature map (top-400 ANOVA genes among the scenario genes, median imputation) is fitted on the adaptation pool of the FIRST cohort of
    the order only and is part of the declared state of every arm (L0own/RefitOwn re-screen on their own adaptation data);
  * the arm is updated cohort by cohort on adaptation pools (one block per cohort); after every step it is scored on the assessment pool of every
    cohort of the scenario: new, old, and unseen (not yet / never used) cohorts.
The scenarios and the seed that fixes the orders are in configs/cohort_scenarios.json.

    python benchmarks/cohorts_run.py --scenarios data/scenarios.csv --cohorts COHORT_DIR --out OUT_DIR \
        --arms Frozen L0 L1 L2 L3 L4 Refit L0own RefitOwn CARTnewest CARTcumulative --seeds 42001 42002 42003 42004 42005 --workers 24
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import itertools
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import ARMS, REFS, macro_f1, make_arm, run_pool  # noqa: E402
from iermt import continuity as cont  # noqa: E402
from iermt.metrics import balanced_accuracy, transition  # noqa: E402
from iermt.screen import fit_screen  # noqa: E402


def cohort_offsets(cohorts):
    """Offset of the patient ids of every cohort of a scenario: (rank + 1) * 1e6, where the rank orders the cohorts by (crc32(name) % 1000, name).
    The ids are unique across the cohorts of a scenario (the earlier offset crc32(name) % 1000 + 1 could collide for two cohorts); the ORDER of the
    offsets equals the order of the earlier offsets whenever those are distinct, and only that order enters the fold assignment, so results of
    scenarios without a collision are unchanged."""
    ranked = sorted(cohorts, key=lambda c: (zlib.crc32(c.encode()) % 1000, c))
    return {c: (i + 1) * 1_000_000 for i, c in enumerate(ranked)}


def load_cohort(root, scenario, cohort, cohorts=None):
    """Arrays of one cohort. ``cohorts`` = all cohorts of the scenario (patient ids unique across them); None = the earlier crc32-based offset."""
    d = np.load(Path(root) / scenario / f"{cohort}.npz", allow_pickle=False)
    g = np.unique(d["groups"], return_inverse=True)[1].ravel().astype(int)
    off = cohort_offsets(cohorts)[cohort] if cohorts is not None else (zlib.crc32(cohort.encode()) % 1000 + 1) * 1_000_000
    return d["x"], d["y"].astype(int), g + off                                                  # globally unique patient ids across cohorts


def split_patients(y, g, seed, cohort, frac=0.6):
    """Patient-level class-stratified split; patients are stratified by the set of classes they carry. Returns (adapt_idx, assess_idx)."""
    rng = np.random.default_rng([int(seed), zlib.crc32(cohort.encode())])
    kinds = {}
    for q in np.unique(g):
        kinds.setdefault(tuple(np.unique(y[g == q])), []).append(q)
    adapt, assess = [], []
    for kind, groups in sorted(kinds.items()):
        a = np.array(sorted(groups))
        rng.shuffle(a)
        n = min(max(1, int(round(frac * len(a)))), len(a) - 1) if len(a) > 1 else len(a)
        adapt += a[:n].tolist()
        assess += a[n:].tolist()
    return np.flatnonzero(np.isin(g, adapt)), np.flatnonzero(np.isin(g, assess))


def orders(cohorts, draw_seed=20261223):
    """Frozen order policy (configs/cohort_scenarios.json): k=2 -> both orders (1 transfer step, no unseen cohort); k=3 -> all 6 ordered pairs (third cohort =
    unseen sentinel); k=4 -> 8 balanced ordered triples (each cohort first twice and unseen twice; fourth cohort = unseen sentinel), drawn with a
    fixed seed before any run. Other k: all ordered pairs."""
    cohorts = sorted(cohorts)
    k = len(cohorts)
    if k == 2:
        return list(itertools.permutations(cohorts, 2))
    if k == 4:
        triples = list(itertools.permutations(cohorts, 3))
        rng = np.random.default_rng(draw_seed)
        while True:
            pick = []
            for first in cohorts:
                cand = [t for t in triples if t[0] == first]
                pick += [cand[i] for i in rng.choice(len(cand), 2, replace=False)]
            unseen = [next(c for c in cohorts if c not in t) for t in pick]
            if all(unseen.count(c) == 2 for c in cohorts):
                return sorted(pick)
    return list(itertools.permutations(cohorts, 2))


def apply_policy(sc, policy):
    """Scenario table -> list of (scenario_id, cohorts) for the scenarios named in the policy file."""
    return [(r.scenario_id, [c for c in str(r.cohorts).split(";") if c]) for _, r in sc.iterrows() if r.scenario_id in policy["scenarios"]]


def run(job):
    root, scen = job["cohorts_root"], job["scenario"]
    genes = np.load(Path(root) / scen / "genes.npy", allow_pickle=False).astype(str)
    cohorts = job["all_cohorts"]
    order = job["order"]
    pools = {}
    for c in cohorts:
        x, y, g = load_cohort(root, scen, c, cohorts)
        ia, ib = split_patients(y, g, job["split_seed"], c)
        pools[c] = dict(adapt=(x[ia], y[ia], g[ia]), assess=(x[ib], y[ib], g[ib]))
    x0, y0, _ = pools[order[0]]["adapt"]
    C = len(np.unique(y0))
    cols, med = fit_screen(x0, y0, 400, C)                                  # feature map of the scenario: first cohort, adaptation pool only
    proj = lambda x: np.where(np.isfinite(x[:, cols]), x[:, cols], med)  # noqa: E731
    arm = make_arm(job["arm"], job["seed"], job.get("options"), cumulative_fixed_panel=True, names=genes)
    is_ref = job["arm"] in REFS
    hist, previous, cum_inputs = [], None, set()
    start, wall0 = time.process_time(), time.time()
    for s, c in enumerate(order):
        xa, ya, ga = pools[c]["adapt"]
        info = arm.update(proj(xa) if is_ref else xa, ya, ga)
        pred, ba, f1 = {}, {}, {}
        for d in cohorts:
            xb, yb, gb = pools[d]["assess"]
            pred[d] = arm.predict(proj(xb) if is_ref else xb)
            ba[d], f1[d] = balanced_accuracy(yb, pred[d], gb), macro_f1(yb, pred[d], gb)
        seen, unseen = list(order[: s + 1]), [d for d in cohorts if d not in order[: s + 1]]
        old = seen[:-1]
        row = dict(step=s, cohort=c, seen=seen, ba=ba, macro_f1=f1,
                   seen_ba=float(np.mean([ba[d] for d in seen])), new_ba=ba[c], old_ba=float(np.mean([ba[d] for d in old])) if old else None,
                   unseen_ba=float(np.mean([ba[d] for d in unseen])) if unseen else None,
                   seen_macro_f1=float(np.mean([f1[d] for d in seen])),
                   internal_nodes=arm.n_internal(), inputs=arm.inputs(), **info)
        rel = arm.relations()
        if rel is not None:
            cum_inputs |= {i for q in rel for i in q}
            row["cumulative_inputs"] = len(cum_inputs)
        if s:
            tr_old = [transition(pools[d]["assess"][1], previous[d], pred[d], pools[d]["assess"][2]) for d in old]
            tr_new = transition(pools[c]["assess"][1], previous[c], pred[c], pools[c]["assess"][2])
            tr_un = [transition(pools[d]["assess"][1], previous[d], pred[d], pools[d]["assess"][2]) for d in unseen]
            for tag, parts in (("old", tr_old), ("new", [tr_new]), ("unseen", tr_un)):
                if parts:
                    row.update({f"{m}_{tag}": float(np.mean([z[m] for z in parts])) for m in parts[0]})
            row["forgetting"] = float(np.mean([ba[d] - prev_ba[d] for d in old]))      # old cohorts: BA after this step minus BA after the previous step
            if arm.structure() is not None and arm.prev is not None:
                Xs = np.concatenate([pools[d]["assess"][0] for d in seen])
                row.update(cont.continuity(arm.prev, arm.structure(), Xs))
        previous, prev_ba = pred, ba
        hist.append(row)
    return dict(job_id=job["job_id"], scenario=job["scenario"], order=list(order), split_seed=job["split_seed"], arm=job["arm"], seed=job["seed"],
                cpu_seconds=time.process_time() - start, wall_seconds=time.time() - wall0, history=hist)


def build_jobs(a):
    sc = pd.read_csv(a.scenarios)
    policy = json.load(open(a.policy))
    jobs = []
    for sid, cohorts in apply_policy(sc, policy):
        if a.only and sid not in a.only:
            continue
        for order in orders(cohorts, policy["order_draw_seed"]):
            for seed in a.seeds:
                for arm in a.arms:
                    jobs.append(dict(job_id=f"{sid}__{'-'.join(order)}__s{seed}__{arm}", scenario=sid, all_cohorts=cohorts,
                                     order=list(order), split_seed=seed, seed=seed, arm=arm, cohorts_root=str(a.cohorts), options=a.options))
    return jobs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenarios", required=True); p.add_argument("--cohorts", required=True); p.add_argument("--out", required=True)
    p.add_argument("--arms", nargs="+", default=["Frozen", "L0", "L1", "L2", "L3", "L4", "Refit"], choices=list(ARMS) + REFS)
    p.add_argument("--seeds", type=int, nargs="+", default=[42001, 42002, 42003, 42004, 42005]); p.add_argument("--workers", type=int, default=24)
    p.add_argument("--policy", default=str(Path(__file__).resolve().parents[1] / "configs" / "cohort_scenarios.json"))
    p.add_argument("--only", nargs="*", help="restrict to these scenario ids")
    p.add_argument("--options-json", default="{}", help="iERMT hyperparameter overrides (smoke tests only; default = the recipe of the article)")
    a = p.parse_args()
    a.options = json.loads(a.options_json)
    sys.exit(1 if run_pool(build_jobs(a), run, a.out, a.workers, "cross") else 0)

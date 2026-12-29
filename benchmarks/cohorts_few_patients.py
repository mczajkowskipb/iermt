#!/usr/bin/env python3
"""Exploratory low-data cross-cohort extension (low-data): the incoming cohorts (every cohort except the first of the order) contribute only
N adaptation patients (class-stratified, seeded, drawn from the usual adaptation pool); the assessment pools are IDENTICAL to the main cross-cohort run, so results are comparable.
The first cohort keeps its full adaptation pool (the source institution trained on all of its data). Frozen order set, seeds 42001-42005, all arms."""
import argparse, json, sys, zlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import cohorts_run as rx
_orig_split = rx.split_patients
_state = {"first": None, "cap": 20}


def split_capped(y, g, seed, cohort, frac=0.6):
    ia, ib = _orig_split(y, g, seed, cohort, frac)
    if cohort == _state["first"]:
        return ia, ib
    rng = np.random.default_rng([int(seed), zlib.crc32(cohort.encode()), 77])
    pats = np.unique(g[ia])
    kinds = {}
    for q in pats:
        kinds.setdefault(tuple(np.unique(y[ia][g[ia] == q])), []).append(q)
    n = _state["cap"]
    if len(pats) <= n:
        return ia, ib
    keep = []
    for kind, qs in sorted(kinds.items()):
        qs = np.array(sorted(qs)); k = max(2, int(round(n * len(qs) / len(pats)))) if len(qs) >= 2 else len(qs)
        keep += rng.choice(qs, min(k, len(qs)), replace=False).tolist()
    return ia[np.isin(g[ia], keep)], ib


rx.split_patients = split_capped
_run = rx.run


def run_low(job):
    _state["first"] = job["order"][0]; _state["cap"] = int(job["cap"])
    r = _run(job); r["cap"] = job["cap"]; return r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenarios", required=True); p.add_argument("--cohorts", required=True); p.add_argument("--out", required=True)
    p.add_argument("--cap", type=int, default=20); p.add_argument("--workers", type=int, default=6)
    p.add_argument("--arms", nargs="+", default=["Frozen", "L0", "L1", "L2", "L3", "L4", "Refit", "L0own", "RefitOwn", "CARTnewest", "CARTcumulative"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42001, 42002, 42003, 42004, 42005])
    p.add_argument("--policy", default=str(Path(__file__).resolve().parents[1] / "configs" / "cohort_scenarios.json"))
    p.add_argument("--only", nargs="*")
    a = p.parse_args(); a.options = {}
    jobs = rx.build_jobs(a)
    for j in jobs:
        j["cap"] = a.cap; j["job_id"] += f"__n{a.cap}"
    sys.exit(1 if rx.run_pool(jobs, run_low, a.out, a.workers, "low-data") else 0)

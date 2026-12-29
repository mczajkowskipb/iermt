#!/usr/bin/env python3
"""Stream experiment: source-data-free updating on partitioned streams (data/make_partitions.py). Arms Frozen..Refit (+ references).

Conventions of benchmarks/streams_external.py: NPZ partitions (x, y, g, lengths); the first half of the blocks trains one update at a time,
the second half are probe blocks; after update k the model is scored on probes[0..k] (seen_ba), on probe k (current_ba) and the
transitions of predictions on probes[0..k-1] (harmful / repaired / changed) are measured against the model after update k-1.
Every iERMT arm crosses each boundary through export_state/import_state of its declared level (see common.py).

    python benchmarks/streams.py --roster data/roster_pilot.csv --partitions PARTITIONS_DIR --out OUT_DIR \
        --arms Frozen L0 L1 L2 L3 L4 Refit --workers 24 [--limit-streams N] [--seeds 42001] [--only-schedule IID]
Resumable: finished job ids in <out>/results.jsonl are skipped; <out>/DONE is written when every job is finished.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import ARMS, REFS, macro_f1, make_arm, run_pool  # noqa: E402
from iermt import continuity as cont  # noqa: E402
from iermt.metrics import balanced_accuracy, transition  # noqa: E402


def load(path):
    d = np.load(path)
    cut = np.cumsum(d["lengths"])[:-1]
    blocks = list(zip(*(np.split(d[k], cut) for k in ("x", "y", "g"))))
    return blocks[: len(blocks) // 2], blocks[len(blocks) // 2:]


def run(job):
    train, probes = load(job["partition"])
    arm = make_arm(job["arm"], job["seed"], job.get("options"), cumulative_fixed_panel=False)        # Refit = 'History' (screen refitted on all rows)
    history, preds, inputs, previous, prev_est = [], [], set(), None, None
    start = time.process_time()
    wall0 = time.time()
    for k, (x, y, g) in enumerate(train):
        info = arm.update(x, y, g)
        predicted = [arm.predict(p[0]) for p in probes[: k + 1]]
        scores = [balanced_accuracy(p[1], q, p[2]) for p, q in zip(probes, predicted)]
        f1 = [macro_f1(p[1], q, p[2]) for p, q in zip(probes, predicted)]
        row = dict(update=k, seen_ba=float(np.mean(scores)), current_ba=scores[-1], old_ba=float(np.mean(scores[:-1])) if k else None,
                   seen_macro_f1=float(np.mean(f1)), current_macro_f1=f1[-1], internal_nodes=arm.n_internal(), inputs=arm.inputs(), **info)
        rel = arm.relations()
        if rel is not None:
            now = {i for q in rel for i in q}
            inputs |= now
            row["cumulative_inputs"] = len(inputs)
        if k:
            parts = [transition(p[1], a, b, p[2]) for p, a, b in zip(probes, previous, predicted)]
            row.update({m: float(np.mean([z[m] for z in parts])) for m in parts[0]})
            if arm.structure() is not None and arm.prev is not None:
                Xp = np.concatenate([p[0] for p in probes[: k + 1]])
                row.update(cont.continuity(arm.prev, arm.structure(), Xp))
        previous = predicted
        history.append(row)
        preds.append([q.astype(int).tolist() for q in predicted])
    return dict(job_id=job["job_id"], task=job["task"], split=job["split"], schedule=job["schedule"], arm=job["arm"], seed=job["seed"],
                cpu_seconds=time.process_time() - start, wall_seconds=time.time() - wall0, history=history, pred=preds)


def build_jobs(a):
    r = pd.read_csv(a.roster)
    if a.only_schedule:
        r = r[r.schedule == a.only_schedule]
    if a.seeds:
        r = r[r.seed.isin(a.seeds)]
    if a.limit_streams:
        keep = r.drop_duplicates(["task", "schedule"]).head(a.limit_streams)[["task", "schedule"]]
        r = r.merge(keep)
    jobs = []
    for _, x in r.iterrows():
        for arm in a.arms:
            jobs.append(dict(job_id=f"{x.task}__{x.split}__{x.schedule}__{arm}__{x.seed}", task=x.task, split=int(x.split), schedule=x.schedule, arm=arm,
                             seed=int(x.seed), partition=str(Path(a.partitions) / x.partition), options=a.options))
    return jobs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--roster", required=True); p.add_argument("--partitions", required=True); p.add_argument("--out", required=True)
    p.add_argument("--arms", nargs="+", default=["Frozen", "L0", "L1", "L2", "L3", "L4", "Refit"], choices=list(ARMS) + REFS)
    p.add_argument("--workers", type=int, default=24); p.add_argument("--seeds", type=int, nargs="*"); p.add_argument("--only-schedule", choices=["IID", "PC1"])
    p.add_argument("--limit-streams", type=int)
    p.add_argument("--options-json", default="{}", help="iERMT hyperparameter overrides (smoke tests only; default = the recipe of the article)")
    a = p.parse_args()
    a.options = json.loads(a.options_json)
    jobs = build_jobs(a)
    # longest first (larger streams) for load balance
    jobs.sort(key=lambda j: -os.path.getsize(j["partition"]))
    sys.exit(1 if run_pool(jobs, run, a.out, a.workers, "stream") else 0)

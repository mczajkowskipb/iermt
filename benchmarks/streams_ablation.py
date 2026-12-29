#!/usr/bin/env python3
"""Memory-component wrapper: memory-component ablations and decay sensitivity on a bounded roster (reuses streams.run unchanged).
Variants are registered in common.ARMS before the worker pool forks. Baselines L0, L2, L4 come from the stream experiment (same partitions and seeds)."""
import argparse, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import common as rc
import streams as rs

FULL = dict(mode="persistent_replay", level="full")
POP = dict(mode="persistent", level="population_pairs")
VARIANTS = {
    # decay sensitivity, one at a time from iERMT (L4); 0.8 is the default of the article and is taken from the stream experiment
    "C_pair0.5": dict(**FULL, options=dict(decay=0.5)), "C_pair0.95": dict(**FULL, options=dict(decay=0.95)), "C_pair1.0": dict(**FULL, options=dict(decay=1.0)),
    "C_stamp0.5": dict(**FULL, options=dict(mem_decay=0.5)), "C_stamp0.95": dict(**FULL, options=dict(mem_decay=0.95)), "C_stamp1.0": dict(**FULL, options=dict(mem_decay=1.0)),
    "C_leaf0": dict(**FULL, options=dict(leaf_decay=0.0)), "C_leaf0.8": dict(**FULL, options=dict(leaf_decay=0.8)),
    # removals from iERMT
    "C_noPairs": dict(**FULL, options=dict(carry_pairs=False)), "C_noStamps": dict(**FULL, options=dict(use_stamps=False)),
    "C_noArchive": dict(**FULL, options=dict(use_archive=False)),
    "C_popReplayOnly": dict(**FULL, options=dict(carry_pairs=False, use_stamps=False, use_archive=False)),
    # additions to the persistent population (L2)
    "C_popPairs": dict(**POP, options=dict(use_stamps=False, use_archive=False)),
    "C_popStamps": dict(**POP, options=dict(carry_pairs=False, use_archive=False)),
    "C_popArchive": dict(**POP, options=dict(carry_pairs=False, use_stamps=False)),
}
for k, v in VARIANTS.items():
    rc.ARMS[k] = dict(v, name=k)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--roster", required=True); p.add_argument("--partitions", required=True); p.add_argument("--out", required=True)
    p.add_argument("--arms", nargs="+", default=list(VARIANTS)); p.add_argument("--workers", type=int, default=24)
    p.add_argument("--seeds", type=int, nargs="*"); p.add_argument("--only-schedule", choices=["IID", "PC1"]); p.add_argument("--limit-streams", type=int)
    a = p.parse_args(); a.options = {}
    jobs = rs.build_jobs(a)
    jobs.sort(key=lambda j: -os.path.getsize(j["partition"]))
    sys.exit(1 if rc.run_pool(jobs, rs.run, a.out, a.workers, "memory") else 0)

#!/usr/bin/env python3
"""Penalty on changing the received tree (Supplementary Section S4).

The fitness of a candidate is increased by ``w * (1 - r)``, where r is the fraction of the tests of the received tree that the candidate
still contains. Only the received tree is used (level L1). The option is ``learner_options=dict(tether=w)`` and is off by default.
Methods: L1p01 (w = 0.01), L1p03 (0.03, reported in the article) and L1p10 (0.10).

    python benchmarks/streams_penalty.py --mode stream --roster data/roster_full.csv --partitions PARTITIONS_DIR --out OUT_DIR --arms L1p03
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common as rc  # noqa: E402

rc.ARMS["L1p01"] = dict(mode="pop_only", level="tree", options=dict(tether=0.01), name="TreeWarm+tether 0.01")
rc.ARMS["L1p03"] = dict(mode="pop_only", level="tree", options=dict(tether=0.03), name="TreeWarm+tether 0.03")
rc.ARMS["L1p10"] = dict(mode="pop_only", level="tree", options=dict(tether=0.10), name="TreeWarm+tether 0.10")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["cross", "stream"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--arms", nargs="+", default=["L1p01", "L1p03", "L1p10"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42001, 42002, 42003, 42004, 42005])
    p.add_argument("--only", nargs="*")
    p.add_argument("--limit-streams", type=int)
    p.add_argument("--only-schedule", choices=["IID", "PC1"])
    p.add_argument("--scenarios", default="data/scenarios.csv")
    p.add_argument("--cohorts", default="cohorts")
    p.add_argument("--policy", default=str(Path(__file__).resolve().parents[1] / "configs" / "cohort_scenarios.json"))
    p.add_argument("--roster", default="data/roster_pilot.csv")
    p.add_argument("--partitions", default="partitions")
    a = p.parse_args()
    a.options = {}
    if a.mode == "cross":
        import cohorts_run as rx
        sys.exit(1 if rc.run_pool(rx.build_jobs(a), rx.run, a.out, a.workers, "tether-cross") else 0)
    import streams as rs
    jobs = rs.build_jobs(a)
    jobs.sort(key=lambda j: -os.path.getsize(j["partition"]))
    sys.exit(1 if rc.run_pool(jobs, rs.run, a.out, a.workers, "tether-stream") else 0)

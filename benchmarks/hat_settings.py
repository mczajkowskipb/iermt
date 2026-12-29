#!/usr/bin/env python3
"""Hoeffding adaptive tree with other grace periods and split confidences (Supplementary Section S4). No setting is selected.

    python benchmarks/hat_settings.py PARTITIONS_DIR out.jsonl --workers 8
"""
import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from streams_external import run

if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("partitions", type=Path); a.add_argument("output"); a.add_argument("--workers", type=int, default=1)
    a.add_argument("--grace", type=int, nargs="+", default=[50, 25, 10]); a.add_argument("--delta", type=float, nargs="+", default=[1e-7, 1e-2])
    a.add_argument("--seeds", type=int, nargs="+", default=[42001, 42002, 42003])
    o = a.parse_args()
    files = sorted(o.partitions.glob("*.npz"))
    jobs = [(str(f), "HAT", 42001, 200, 1e-7, {}) for f in files]                       # default setting
    jobs += [(str(f), "HAT", s, g, d, {}) for s, g, d, f in itertools.product(o.seeds, o.grace, o.delta, files)]
    with ProcessPoolExecutor(o.workers) as pool, open(o.output, "w") as out:
        for r in pool.map(run, jobs):
            out.write(json.dumps(r) + "\n"); out.flush()

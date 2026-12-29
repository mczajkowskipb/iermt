#!/usr/bin/env python3
"""iERMT trained in one batch (comparison with EMTTree+RX, Section 5.6 of the article).

Input: NPZ files of data/make_partitions.py --batch (two blocks: training and test).

    python benchmarks/batch.py PARTITIONS_DIR out.csv --seeds 42001 42002 --workers 8
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from iermt import IERMTClassifier
from iermt.metrics import balanced_accuracy
from streams_external import load


def run(job):
    path, seed, options = job
    (train,), (test,) = load(path)
    start = time.process_time()
    m = IERMTClassifier(random_state=seed, **options).fit(train[0], train[1], train[2])
    return dict(partition=Path(path).stem, seed=seed, cpu_seconds=time.process_time() - start,
                balanced_accuracy=balanced_accuracy(test[1], m.predict(test[0]), test[2]), internal_nodes=m.learner_.deployed.n_internal())


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("partitions", type=Path); a.add_argument("output"); a.add_argument("--seeds", nargs="+", type=int, default=[42001])
    a.add_argument("--workers", type=int, default=1); a.add_argument("--config")
    o = a.parse_args()
    options = json.load(open(o.config))["iermt"] if o.config else {}
    jobs = [(str(f), s, options) for f, s in itertools.product(sorted(o.partitions.glob("*.npz")), o.seeds)]
    with ProcessPoolExecutor(o.workers) as pool:
        pd.DataFrame(pool.map(run, jobs)).to_csv(o.output, index=False)

#!/usr/bin/env python3
"""Streams: external incremental learners and CART (Table 5).

Input: a directory of NPZ files written by data/make_partitions.py (arrays x, y, g, lengths; the first
half of the blocks trains, the second half probes). Output: one JSON line per stream, arm and seed.

    python benchmarks/streams_external.py PARTITIONS out.jsonl --arms HAT VFDT EFDT ARF Online CARTnewest CARTall --seeds 42001 42002 42003 42004 42005
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse, itertools, json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from iermt import IERMTStream
from iermt.metrics import balanced_accuracy, jaccard, transition

EVO = {"Restart": "cold", "RestartReplay": "cold_replay", "Persist": "persistent", "iERMT": "persistent_replay", "Frozen": "cold", "History": "cold"}
ARMS = [*EVO, "Online", "HAT", "VFDT", "EFDT", "ARF", "CARTnewest", "CARTall"]


def load(path):
    d = np.load(path)
    cut = np.cumsum(d["lengths"])[:-1]
    blocks = list(zip(*(np.split(d[k], cut) for k in ("x", "y", "g"))))
    return blocks[: len(blocks) // 2], blocks[len(blocks) // 2:]


class River:
    """Adapter for the instance-incremental learners of River (HAT, VFDT, EFDT, adaptive random forest)."""
    def __init__(self, arm, seed, grace, delta):
        from river import forest, tree
        cls = {"HAT": tree.HoeffdingAdaptiveTreeClassifier, "VFDT": tree.HoeffdingTreeClassifier, "EFDT": tree.ExtremelyFastDecisionTreeClassifier}
        self.m = cls[arm](grace_period=grace, delta=delta, **({"seed": seed} if arm == "HAT" else {})) if arm in cls else forest.ARFClassifier(seed=seed, n_models=10)

    def update(self, x, y, g):
        for r, c in zip(x, y):
            self.m.learn_one(dict(enumerate(r)), int(c))

    def predict(self, x):
        return np.array([int(self.m.predict_one(dict(enumerate(r))) or 0) for r in x])


class Cart:
    """scikit-learn CART refitted at every update on the newest block ('CARTnewest') or on all patients seen ('CARTall'); balanced class weights."""
    def __init__(self, arm, seed):
        self.arm, self.seed, self.seen = arm, seed, []

    def update(self, x, y, g):
        from sklearn.tree import DecisionTreeClassifier
        self.seen.append((x, y)); X, Y = (x, y) if self.arm == "CARTnewest" else map(np.concatenate, zip(*self.seen))
        self.m = DecisionTreeClassifier(class_weight="balanced", min_samples_leaf=1, random_state=self.seed).fit(X, Y)

    def predict(self, x):
        return self.m.predict(x)


class Online:
    def __init__(self, seed, classes):
        self.m, self.classes = SGDClassifier(loss="log_loss", alpha=1e-4, random_state=seed, shuffle=False), classes

    def update(self, x, y, g):
        if not hasattr(self, "scale"):
            self.scale = StandardScaler().fit(x)
        self.m.partial_fit(self.scale.transform(x), y, classes=self.classes)

    def predict(self, x):
        return self.m.predict(self.scale.transform(x))


class Blocks:
    """iERMT modes, the frozen first-block model and the refit on all blocks."""
    def __init__(self, arm, seed, options):
        self.arm, self.seed, self.options, self.seen = arm, seed, options, []
        self.m = self.new()

    def new(self):
        return IERMTStream(EVO[self.arm], random_state=self.seed, **self.options)

    def update(self, x, y, g):
        if self.arm == "Frozen" and self.seen:
            return
        self.seen.append((x, y, g))
        if self.arm == "History":
            self.m = self.new()
            x, y, g = map(np.concatenate, zip(*self.seen))
        self.m.partial_fit(x, y, g)

    def predict(self, x):
        return self.m.predict(x)

    def pairs(self):
        return self.m.relations()


def run(job):
    path, arm, seed, grace, delta, options = job
    train, probes = load(path)
    model = River(arm, seed, grace, delta) if arm in ("HAT", "VFDT", "EFDT", "ARF") else Cart(arm, seed) if arm.startswith("CART") else Online(seed, np.unique(train[0][1])) if arm == "Online" else Blocks(arm, seed, options)
    start, previous, pairs, inputs, history = time.process_time(), None, None, set(), []
    for k, (x, y, g) in enumerate(train):
        model.update(x, y, g)
        predicted = [model.predict(p[0]) for p in probes[: k + 1]]
        scores = [balanced_accuracy(p[1], q, p[2]) for p, q in zip(probes, predicted)]
        row = dict(update=k, seen_ba=float(np.mean(scores)), current_ba=scores[-1])
        if isinstance(model, Blocks):
            new = model.pairs()
            now = {i for q in new for i in q}
            inputs |= now
            row.update(active_inputs=len(now), cumulative_inputs=len(inputs))
            if k:
                row["pair_continuity"] = jaccard(pairs, new)
            pairs = new
        if k:
            parts = [transition(p[1], a, b, p[2]) for p, a, b in zip(probes, previous, predicted)]
            row.update({m: float(np.mean([z[m] for z in parts])) for m in parts[0]})
        previous = predicted
        history.append(row)
    return dict(stream=Path(path).stem, arm=arm, seed=seed, grace=grace if arm in ("HAT", "VFDT", "EFDT") else None, delta=delta if arm in ("HAT", "VFDT", "EFDT") else None,
                cpu_seconds=time.process_time() - start, history=history)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("partitions"); a.add_argument("output")
    a.add_argument("--arms", nargs="+", default=["iERMT", "RestartReplay"], choices=ARMS)
    a.add_argument("--seeds", nargs="+", type=int, default=[42001])
    a.add_argument("--grace", type=int, default=200); a.add_argument("--delta", type=float, default=1e-7)
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("--config", help="JSON file with iERMT parameters (configs/paper.json)")
    o = a.parse_args()
    options = json.load(open(o.config))["iermt"] if o.config else {}
    files = sorted(Path(o.partitions).glob("*.npz"))
    if not files:
        a.error("no NPZ partitions found")
    jobs = [(str(f), arm, s, o.grace, o.delta, options) for f, arm, s in itertools.product(files, o.arms, o.seeds)]
    with ProcessPoolExecutor(o.workers) as pool, open(o.output, "w") as out:
        for r in pool.map(run, jobs):
            out.write(json.dumps(r) + "\n"); out.flush()

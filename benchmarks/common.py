"""Shared code of the transfer experiments: arms Frozen..Refit (+L0own, RefitOwn), reference learners, metrics, job checkpointing.
Used by streams.py and cohorts_run.py.

Every iERMT arm crosses each block/cohort boundary through iermt.transfer.export_state / import_state: the next update runs on a
NEW estimator that received nothing but the exported declared state (level of the arm) and the hyperparameters.
Refit (cumulative refit) and the references are not source-data-free by construction (they re-read all earlier adaptation data).
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import sys
import time
from pathlib import Path

import numpy as np

from iermt import IERMTStream
from iermt import continuity as cont
from iermt import transfer as tr
from iermt.metrics import _weights

# arm -> (api mode, transferred level, learner options)
ARMS = {
    "Frozen": dict(mode="cold", level="tree", frozen=True, name="Frozen"),
    "L0": dict(mode="cold", level="none", options=dict(carry_pairs=False), name="Scratch-newest"),
    "L0own": dict(mode="cold", level="none", options=dict(carry_pairs=False), own_panel=True, name="Scratch-newest, own panel"),
    "L1": dict(mode="pop_only", level="tree", name="TreeWarm"),
    "L2": dict(mode="pop_only", level="population", name="PopOnly"),
    "L3": dict(mode="persistent", level="population_pairs", name="Persist"),
    "L4": dict(mode="persistent_replay", level="full", name="iERMT"),
    "Refit": dict(mode="cold", cumulative=True, name="Cumulative refit (History)"),
    "RefitOwn": dict(mode="cold", cumulative=True, own_panel=True, name="Cumulative refit, own panel"),
}
IERMT_ARMS = list(ARMS)
REFS = ["CARTnewest", "CARTcumulative"]


def macro_f1(y, p, g):
    """Macro-F1 with one vote per patient within each class (same weighting as balanced accuracy)."""
    y, p = np.asarray(y), np.asarray(p)
    w = _weights(y, np.asarray(g))
    f = []
    for c in np.union1d(np.unique(y), np.unique(p)):
        tp = w[(y == c) & (p == c)].sum()
        denom = w[y == c].sum() + w[p == c].sum()
        f.append(2 * tp / denom if denom > 0 else 0.0)
    return float(np.mean(f))


class IermtArm:
    """One of Frozen..RefitOwn. ``cumulative_fixed_panel``: Refit refits on all earlier data with the panel received from the first update
    (B) instead of re-screening (stream experiment: the 'History' arm of the article, screen refitted on all rows)."""

    def __init__(self, arm, seed, options=None, cumulative_fixed_panel=False, names=None):
        self.arm, self.seed, self.spec = arm, int(seed), ARMS[arm]
        self.names = names
        self.options = dict(options or {})
        self.fixed_panel = cumulative_fixed_panel and not self.spec.get("own_panel", False)
        self.est = self.prev = None
        self.pending = None
        self.seen = []
        self.k = 0
        self.panel = None

    def _factory(self):
        return IERMTStream(self.spec["mode"], random_state=self.seed, learner_options=self.spec.get("options") or None, **self.options)

    def update(self, x, y, g):
        s = self.spec
        info = dict(cpu_update=0.0, cpu_boundary=0.0, ind_evals=0, distinct_evals=0, gens=0, state_bytes=0, warm_filled=0, warm_fallback=0, updated=True)
        self.prev = self.est
        if s.get("frozen") and self.k:
            info["updated"] = False
            info["state_bytes"] = self.last_bytes
            self.k += 1
            return info
        tic = time.process_time()
        if s.get("cumulative"):
            self.seen.append((x, y, g))
            X, Y, G = map(np.concatenate, zip(*self.seen))
            est = self._factory()
            est.partial_fit(X, Y, G, feature_map=self.panel if self.fixed_panel else None, feature_names=self.names)
            if self.panel is None:
                self.panel = (est.columns_.copy(), est.medians_.copy())
            info["cpu_update"] = time.process_time() - tic
            info["state_bytes"] = int(X.nbytes + Y.nbytes + G.nbytes)          # all earlier adaptation patients are kept
        else:
            if self.pending is None or s.get("own_panel"):
                est = self._factory()
                est.partial_fit(x, y, g, feature_names=self.names)
            else:
                est = tr.import_state(*self.pending, self._factory())
                info["cpu_boundary"] = time.process_time() - tic
                tic = time.process_time()
                est.partial_fit(x, y, g)
            info["cpu_update"] = time.process_time() - tic
            tic = time.process_time()
            meta, arrays = tr.export_state(est, s["level"])
            info["state_bytes"] = len(json.dumps(meta, separators=(",", ":")).encode()) + (len(tr._npz_bytes(arrays)) if arrays else 0)
            self.pending = (meta, arrays)
            info["cpu_boundary"] += time.process_time() - tic
        L = est.learner_
        info.update(ind_evals=int(L.last_step_ind_evals), distinct_evals=int(L.last_step_distinct_evals), gens=int(L.last_actual_gen),
                    warm_filled=int(L.last_warm_filled), warm_fallback=int(L.last_warm_fallback))
        self.est = est
        self.last_bytes = info["state_bytes"]
        self.k += 1
        return info

    def predict(self, x):
        return self.est.predict(x).astype(int)

    def structure(self):
        return self.est

    def relations(self):
        return {frozenset(p) for p in self.est.relations()}

    def n_internal(self):
        return self.est.learner_.deployed.n_internal()

    def inputs(self):
        return self.est.learner_.panel_genes()


class RefArm:
    """CART on the newest cohort or on all cohorts so far (balanced class weights), on the same input panel."""

    def __init__(self, arm, seed):
        self.arm, self.seed, self.seen, self.est, self.prev = arm, int(seed), [], None, None

    def update(self, x, y, g):
        from sklearn.tree import DecisionTreeClassifier
        tic = time.process_time()
        self.seen.append((x, y))
        X, Y = (x, y) if self.arm == "CARTnewest" else map(np.concatenate, zip(*self.seen))
        self.m = DecisionTreeClassifier(class_weight="balanced", random_state=self.seed).fit(X, Y)
        return dict(cpu_update=time.process_time() - tic, cpu_boundary=0.0, ind_evals=0, distinct_evals=0, gens=0,
                    state_bytes=int(X.nbytes + Y.nbytes) if "cumulative" in self.arm else 0, warm_filled=0, warm_fallback=0, updated=True)

    def predict(self, x):
        return np.asarray(self.m.predict(x)).astype(int)

    def structure(self):
        return None

    def relations(self):
        return None

    def n_internal(self):
        return int(self.m.tree_.n_leaves - 1)

    def inputs(self):
        return int(len({int(j) for j in self.m.tree_.feature if j >= 0}))


def make_arm(arm, seed, options=None, cumulative_fixed_panel=False, names=None):
    return RefArm(arm, seed) if arm in REFS else IermtArm(arm, seed, options, cumulative_fixed_panel, names)


def append_line(path, record):
    """Atomic append of one JSON line (single write call + fsync)."""
    line = (json.dumps(record, default=float) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)


def finished_ids(path):
    done = set()
    p = Path(path)
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue          # a torn last line is simply rerun
            if r.get("status") == "ok":
                done.add(r["job_id"])
    return done


def run_pool(jobs, worker, out_dir, workers, label):
    """Run ``jobs`` (dicts with 'job_id') with a ProcessPoolExecutor; checkpoint each result; write DONE when all finished OK."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = out_dir / "results.jsonl"
    if res.exists() and res.stat().st_size and not res.read_bytes().endswith(b"\n"):
        with open(res, "ab") as fh:                    # a torn last line from a killed run: terminate it so the next record is intact
            fh.write(b"\n")
    done = finished_ids(res)
    todo = [j for j in jobs if j["job_id"] not in done]
    print(f"[{label}] {len(jobs)} jobs, {len(done)} finished, {len(todo)} to run on {workers} workers", flush=True)
    bad = 0
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        futs = {pool.submit(worker, j): j for j in todo}
        for n, f in enumerate(as_completed(futs), 1):
            j = futs[f]
            try:
                r = f.result()
                r["status"] = "ok"
            except Exception as e:                      # record and continue; the job is retried at the next launch
                import traceback
                r = dict(job_id=j["job_id"], status="error", error=repr(e), trace=traceback.format_exc()[-1500:])
                bad += 1
            append_line(res, r)
            if n % 10 == 0 or n == len(todo):
                print(f"[{label}] {n}/{len(todo)} done, {bad} errors, {time.time() - t0:.0f}s", flush=True)
    if not bad and {j["job_id"] for j in jobs} <= finished_ids(res):
        (out_dir / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    return bad

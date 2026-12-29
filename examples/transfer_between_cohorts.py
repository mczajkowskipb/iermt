"""Transfer a tree between two cohorts without moving any patient data (synthetic data; no scientific claim).

Site A trains on its own patients and exports a declared state (level L1: the deployed tree, a few kilobytes plus the feature map).
Site B receives only that state, completes it to a population with the existing mutation operators (warm start) and updates it on its own
patients. Run time: about a minute on one core.

    python examples/transfer_between_cohorts.py
"""
import tempfile

import numpy as np

from iermt import IERMTStream, continuity, transfer
from iermt.metrics import balanced_accuracy

FAST = dict(alpha_size=0.01, population=20, max_generations=40, min_generations=10, patience=None, arities=(1,), random_state=42001)
GENES = [f"GENE{i:03d}" for i in range(60)]


def cohort(n, scale, shift, seed):
    """Two classes that differ in the relation GENE003 > GENE007; each cohort has its own measurement scale (a platform effect)."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.zeros(n // 2), np.ones(n - n // 2)].astype(int)
    x = rng.normal(size=(n, len(GENES)))
    x[:, 3] += 2.0 * (y - 0.5)
    x[:, 7] -= 2.0 * (y - 0.5)
    return x * scale + shift, y, np.arange(n)


def split(x, y, g, seed=0):
    idx = np.random.default_rng(seed).permutation(len(y))
    cut = int(0.6 * len(y))
    a, b = idx[:cut], idx[cut:]
    return (x[a], y[a], g[a]), (x[b], y[b], g[b])


if __name__ == "__main__":
    adapt_a, test_a = split(*cohort(300, 1.0, 0.0, 1))
    adapt_b, test_b = split(*cohort(100, 2.5, 3.0, 2))

    # ---- site A: train, export the declared state L1 (tree), write it to a directory, forget everything else
    model_a = IERMTStream("pop_only", **FAST)
    model_a.partial_fit(adapt_a[0], adapt_a[1], adapt_a[2], feature_names=GENES)
    meta, arrays = transfer.export_state(model_a, "tree")
    print("site A tree:", {n: rel for n, rel in transfer.tree_named(model_a).items()})
    for level in transfer.LEVELS:
        print(f"  state {level:17s}: {transfer.state_bytes(model_a, level):9d} bytes")
    with tempfile.TemporaryDirectory() as folder:
        transfer.write_state(meta, arrays, folder)          # state.json (+ arrays.npz for the levels that have dense arrays)
        meta_b, arrays_b = transfer.read_state(folder)      # this is all that reaches site B

    # ---- site B: import the state, adapt on B's own adaptation patients, compare with a scratch model
    model_b = transfer.import_state(meta_b, arrays_b, IERMTStream("pop_only", **FAST))
    model_b.partial_fit(*adapt_b)
    scratch = IERMTStream("cold", **FAST).partial_fit(*adapt_b)
    print("balanced accuracy on B's assessment patients: received+adapted %.3f, scratch %.3f, frozen A tree %.3f" % (
        balanced_accuracy(test_b[1], model_b.predict(test_b[0]), test_b[2]),
        balanced_accuracy(test_b[1], scratch.predict(test_b[0]), test_b[2]),
        balanced_accuracy(test_b[1], transfer.import_state(meta_b, arrays_b, IERMTStream("pop_only", **FAST)).predict(test_b[0]), test_b[2])))
    print("continuity of the tree from A to B:", {k: round(v, 3) for k, v in continuity.continuity(
        transfer.import_state(meta_b, arrays_b, IERMTStream("pop_only", **FAST)), model_b, test_b[0]).items()})
    print("rules after adaptation:\n" + model_b.export_rules())

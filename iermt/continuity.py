"""Structure continuity between two fitted estimators (IERMTClassifier/IERMTStream) and case-study tree export.

A *test* is an ordered relation (gene_hi > gene_lo) taken from a signed edge id, so a reversed relation is a different test.
A *pair* is the unordered gene pair (the unit used by ``IERMTClassifier.relations``). A *path* of a patient is the sequence of
(node test set, branch) decisions from the root to the leaf, so it is comparable between trees whose node ids differ.
"""
import numpy as np

from .relations import votes
from .transfer import tree_named


def _jacc(a, b):
    return len(a & b) / len(a | b) if (a | b) else float("nan")


def tests_of(est):
    """Set of signed ordered tests of the deployed tree: {(gene_hi, gene_lo)}."""
    return {(a, b) for rel in tree_named(est).values() for a, b, _ in rel}


def pairs_of(est):
    return {frozenset((a, b)) for a, b in tests_of(est)}


def genes_of(est):
    return {g for t in tests_of(est) for g in t}


def root_tests(est):
    return frozenset((a, b) for a, b, _ in tree_named(est).get(0, []))


def paths(est, X):
    """Semantic root-to-leaf path of every row of X (raw input space of the estimator): tuple of (frozenset(tests), branch)."""
    z = est._transform(X)
    L = est.learner_
    edges = L._get_edges()
    nodes = L.deployed.nodes
    named = tree_named(est)
    key = {nid: frozenset((a, b) for a, b, _ in rel) for nid, rel in named.items()}
    out = []
    for row in z:
        cur, path = 0, []
        while cur in nodes:
            node = nodes[cur]
            total = votes(row[None], edges, node.preds).sum()
            right = int(total > 0) if total else int(node.default_child)
            path.append((key[cur], right))
            cur = 2 * cur + 1 + right
        out.append(tuple(path))
    return out


def continuity(before, after, X_assess=None):
    """Continuity of the deployed trees of two estimators. X_assess: raw matrix of the assessment patients (optional)."""
    tb, ta = tests_of(before), tests_of(after)
    gb, ga = genes_of(before), genes_of(after)
    pb, pa = pairs_of(before), pairs_of(after)
    out = dict(gene_jaccard=_jacc(gb, ga), pair_jaccard=_jacc(pb, pa),
               test_jaccard=_jacc(tb, ta),
               preserved_test_frac=(len(tb & ta) / len(tb)) if tb else float("nan"),
               root_same=float(root_tests(before) == root_tests(after)) if tb and ta else float("nan"),
               n_tests_before=len(tb), n_tests_after=len(ta), n_genes_before=len(gb), n_genes_after=len(ga))
    if X_assess is not None and len(X_assess):
        pbf, paf = paths(before, X_assess), paths(after, X_assess)
        out["path_agreement"] = float(np.mean([a == b for a, b in zip(pbf, paf)]))
        out["path_step_jaccard"] = float(np.mean([_jacc(set(a), set(b)) if (a or b) else 1.0 for a, b in zip(pbf, paf)]))   # softer: shared (test set, branch) steps
    return out


def tree_dict(est):
    """Deployed tree as a plain dict for case-study plotting: named relations, default child, node class counts, leaves."""
    L = est.learner_
    ind = L.deployed
    named = tree_named(est)
    post, prior = ind.compute_posteriors(L.backoff_m)
    classes = np.asarray(est.classes_).tolist()
    out = {"classes": classes, "prior": np.asarray(prior).tolist(), "nodes": {}}
    for nid in ind.all_node_ids():
        rec = {"counts": ind.leaf_counts[nid].tolist(), "posterior": np.asarray(post[nid]).tolist()}
        if nid in ind.nodes:
            sn = ind.nodes[nid]
            rec.update(kind="split", tests=[{"hi": a, "lo": b, "signed_edge_id": s} for a, b, s in named[nid]],
                       default_child=int(sn.default_child), left=2 * nid + 1, right=2 * nid + 2)
        else:
            rec.update(kind="leaf")
        out["nodes"][int(nid)] = rec
    return out

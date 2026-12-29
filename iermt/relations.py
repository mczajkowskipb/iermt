"""Relation outcomes, votes and class-conditional pair counts."""
import numpy as np
from numba import njit


@njit(cache=True)
def block_counts(x, y, e, C):
    h = np.zeros((C, len(e), 4), np.int64)
    for i in range(len(x)):
        for j in range(len(e)):
            a, b = x[i, e[j, 0]], x[i, e[j, 1]]
            r = (
                3
                if not (np.isfinite(a) and np.isfinite(b))
                else (0 if a > b else (1 if a < b else 2))
            )
            h[y[i], j, r] += 1
    return h


def safe_contrast(h):
    return (h[:, :, 0] - h[:, :, 1]) / np.maximum(1.0, h.sum(2))


def votes(x, e, p):
    p = np.asarray(p, int)
    a, b = x[:, e[abs(p) - 1, 0]], x[:, e[abs(p) - 1, 1]]
    return (
        ((a > b).astype(int) - (a < b).astype(int))
        * np.sign(p)
        * (np.isfinite(a) & np.isfinite(b))
    )


def vote_arm_predict(s, x, e, temp, policy, prior_p1):
    v = votes(x, e, s)
    n = (v != 0).sum(1)
    m = v.sum(1) / np.maximum(n, 1)
    return (
        np.where(n, 1 / (1 + np.exp(-temp * m)), prior_p1),
        m,
        dict(
            patient_abstained=n == 0,
            node_evals=len(x),
            pred_evals=v.size,
            pred_ties=(v == 0).sum(),
            pred_unavail=0,
            node_vote_zero=(m == 0).sum(),
        ),
    )


def upper_tri_edges(P):
    return np.array(np.triu_indices(P, 1), np.int32).T.copy()


def distinct_genes_in_preds(p, e):
    return set(e[np.abs(p) - 1].ravel().tolist()) if len(p) else set()


def eval_single_rxa_routes_margin_nb(x, e, p):
    v = votes(x, e, p).sum(1)
    return np.where(v == 0, 2, v > 0), abs(v) / len(p)

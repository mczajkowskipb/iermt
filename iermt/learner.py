"""Evolutionary induction of a single relational decision tree from labelled blocks.

Nodes are odd-sized majority votes of within-row comparisons x_a > x_b. The module holds the
compiled evaluation kernels, the tree individual and the learner. This is the code that produced
the results of the article, without the telemetry of the experiment runner.
"""
import copy
import itertools
import math
import pickle
import numpy as np
from numba import njit

from .stopping import Incumbent

from .relations import safe_contrast, block_counts
from .relations import (
    upper_tri_edges,
    distinct_genes_in_preds,
    eval_single_rxa_routes_margin_nb,
)
from .trees import (
    compress_rows_to_ranks_nb,
    decompress_ranks_to_float_nb,
    tree_edit_distance,
    _extract_subtree,
    _delete_subtree,
    _insert_subtree,
)


# ---------------------------------------------------------------------------
# Strict Label-Bounds Guard & Multiclass Helpers
# ---------------------------------------------------------------------------


def validate_labels(y, n_classes=None):
    """
    Validate class labels strictly BEFORE any Numba kernel invocation.
    Prevents out-of-bounds memory corruption / SIGABRT and silent binarisation.
    Returns (yb: int64[N], C: int).
    """
    y_arr = np.asarray(y)
    if y_arr.ndim != 1:
        y_arr = y_arr.ravel()
    if len(y_arr) == 0:
        raise ValueError("Empty label vector y.")
    if np.issubdtype(y_arr.dtype, np.floating):
        if not np.all(np.isfinite(y_arr)):
            raise ValueError("Non-finite values in label vector y.")
        if not np.all(y_arr == np.floor(y_arr)):
            raise ValueError("Non-integer floating labels in y.")
    yb = y_arr.astype(np.int64)
    y_min = int(yb.min())
    y_max = int(yb.max())
    if y_min < 0:
        raise ValueError(f"Negative class label {y_min} not allowed.")
    if n_classes is None:
        C = max(2, y_max + 1)
    else:
        C = int(n_classes)
        if C < 2:
            raise ValueError(f"n_classes must be >= 2, got {C}")
        if y_max >= C:
            raise ValueError(
                f"Label out of bounds: max(y)={y_max} >= n_classes={C} "
                f"(guarded before Numba indexing)."
            )
    return yb, C


def balanced_gini_gain_mc(R, min_child_rows=2):
    """
    Native C-class balanced Gini gain from class-by-route table R of shape (C, 3),
    where columns are [0:LEFT, 1:RIGHT, 2:UNDECIDED].
    """
    C = R.shape[0]
    n_sl = int(R[:, 0].sum())
    n_sr = int(R[:, 1].sum())
    default_child = 0 if n_sl >= n_sr else 1
    eligible = (n_sl >= min_child_rows) and (n_sr >= min_child_rows)

    if C == 2:
        N0 = float(R[0, 0] + R[0, 1] + R[0, 2])
        N1 = float(R[1, 0] + R[1, 1] + R[1, 2])
        if N0 <= 0.0 or N1 <= 0.0:
            return 0.0, False, default_child
        if default_child == 0:
            cl0 = float(R[0, 0] + R[0, 2])
            cl1 = float(R[1, 0] + R[1, 2])
            cr0 = float(R[0, 1])
            cr1 = float(R[1, 1])
        else:
            cl0 = float(R[0, 0])
            cl1 = float(R[1, 0])
            cr0 = float(R[0, 1] + R[0, 2])
            cr1 = float(R[1, 1] + R[1, 2])
        wl0 = 0.5 * (cl0 / N0)
        wl1 = 0.5 * (cl1 / N1)
        Wl = wl0 + wl1
        wr0 = 0.5 * (cr0 / N0)
        wr1 = 0.5 * (cr1 / N1)
        Wr = wr0 + wr1
        Gl = (2.0 * (wl0 / Wl) * (wl1 / Wl)) if Wl > 0.0 else 0.0
        Gr = (2.0 * (wr0 / Wr) * (wr1 / Wr)) if Wr > 0.0 else 0.0
        gain = 0.5 - (Wl * Gl + Wr * Gr)
        if gain < 0.0:
            gain = 0.0
        elif gain > 0.5:
            gain = 0.5
        return float(gain), bool(eligible), int(default_child)

    # Native C > 2 balanced Gini gain
    N_c = R.sum(axis=1).astype(np.float64)
    act = np.flatnonzero(N_c > 0.0)
    C_act = len(act)
    if C_act < 2:
        return 0.0, False, default_child

    if default_child == 0:
        cl = (R[act, 0] + R[act, 2]).astype(np.float64)
        cr = R[act, 1].astype(np.float64)
    else:
        cl = R[act, 0].astype(np.float64)
        cr = (R[act, 1] + R[act, 2]).astype(np.float64)

    inv_c = 1.0 / float(C_act)
    wl = inv_c * (cl / N_c[act])
    wr = inv_c * (cr / N_c[act])
    Wl = float(wl.sum())
    Wr = float(wr.sum())
    Gl = (1.0 - float(np.sum((wl / Wl) ** 2))) if Wl > 0.0 else 0.0
    Gr = (1.0 - float(np.sum((wr / Wr) ** 2))) if Wr > 0.0 else 0.0
    G_par = 1.0 - inv_c
    gain = G_par - (Wl * Gl + Wr * Gr)
    if gain < 0.0:
        gain = 0.0
    elif gain > G_par:
        gain = G_par
    return float(gain), bool(eligible), int(default_child)


def nominate_multiclass_pairs(S_blend, K_pool):
    """
    Nominate top K_pool signed 1-based pair IDs from blended class contrast S_blend[C, n_edges].
    - For C == 2: nomination using v = S_blend[1] - S_blend[0].
    - For C > 2: balanced union across global max-min range AND every unordered class pair (a, b)
      so minority/nested subtype splits are always represented in the pool.
    """
    C, M = S_blend.shape
    K_use = min(int(K_pool), M)
    if C == 2:
        v = S_blend[1] - S_blend[0]
        ix = np.argpartition(-np.abs(v), K_use - 1)[:K_use]
        ids = ix[np.argsort(-np.abs(v[ix]), kind="stable")]
        return np.where(v[ids] >= 0.0, ids + 1, -(ids + 1)).astype(np.int32)

    # C > 2: gather per-pair-of-classes top lists + global range list, round-robin dedup
    n_pairs_cls = C * (C - 1) // 2
    per_slot = max(8, min(M, (2 * K_use) // max(1, n_pairs_cls + 1) + 4))
    ranked_lists = []

    # 1. Global range across classes
    c_max = np.argmax(S_blend, axis=0)
    c_min = np.argmin(S_blend, axis=0)
    r_all = S_blend[c_max, np.arange(M)] - S_blend[c_min, np.arange(M)]
    k0 = min(M, max(per_slot, K_use))
    ix0 = np.argpartition(-r_all, k0 - 1)[:k0]
    ids0 = ix0[np.argsort(-r_all[ix0], kind="stable")]
    sids0 = np.where(c_max[ids0] >= c_min[ids0], ids0 + 1, -(ids0 + 1)).astype(np.int32)
    ranked_lists.append(sids0)

    # 2. All unordered class pairs (a < b): v_ab = S[b] - S[a]
    for a in range(C):
        for b in range(a + 1, C):
            v_ab = S_blend[b] - S_blend[a]
            av = np.abs(v_ab)
            kp = min(M, per_slot)
            ixp = np.argpartition(-av, kp - 1)[:kp]
            idsp = ixp[np.argsort(-av[ixp], kind="stable")]
            sidsp = np.where(v_ab[idsp] >= 0.0, idsp + 1, -(idsp + 1)).astype(np.int32)
            ranked_lists.append(sidsp)

    # Round-robin merge preserving distinct unsigned pairs
    out = []
    seen_u = set()
    ptrs = [0] * len(ranked_lists)
    while len(out) < K_use:
        progressed = False
        for li, arr in enumerate(ranked_lists):
            while ptrs[li] < len(arr):
                sid = int(arr[ptrs[li]])
                ptrs[li] += 1
                u = abs(sid)
                if u not in seen_u:
                    seen_u.add(u)
                    out.append(sid)
                    progressed = True
                    break
            if len(out) >= K_use:
                break
        if not progressed:
            break
    return np.asarray(out, dtype=np.int32)


def make_stratified_folds_mc(y, n_folds, seed, C):
    """
    Deterministic stratified K-fold assignment fold_ids[N] in {0..n_folds-1} for any C >= 2.
    """
    n = len(y)
    fold_ids = np.zeros(n, dtype=np.int32)
    rng = np.random.default_rng(int(seed))
    for c in range(C):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        for pos, row_i in enumerate(idx):
            fold_ids[row_i] = pos % n_folds
    return fold_ids


# ---------------------------------------------------------------------------
# Numba-Accelerated Native C-Class Exact Kernels
# ---------------------------------------------------------------------------


@njit(cache=True)
def eval_tree_cv_mc_nb(
    X,
    y,
    fold_ids,
    n_folds,
    edges,
    n_nodes,
    is_int,
    arity,
    preds_mat,
    dchild,
    left_ch,
    right_ch,
    parent_arr,
    backoff_m,
    C,
):
    """
    Native C-class single-pass exact Numba evaluation of a flattened typed tree on (X, y)
    with deterministic stratified K-fold cross-fitting of Dirichlet parent-backoff leaf posteriors.
    Assumes caller ran validate_labels(y, C) so 0 <= y[i] < C for all i.

    Returns:
      err_bal_cv   : float64  1.0 - macro recall (BA) of out-of-fold predictions
      cons_aligned : float64  patient-weighted mean (Cons(node) - 0.5) over internal nodes
      node_err     : float64[n_nodes] out-of-fold error rate per node
      node_visits  : int64[n_nodes]   total samples visiting each node
      node_evals   : int64            total internal node evaluations performed
      k_hist       : int64[n_nodes, C, 10] exact per-class k-histogram (all-active rows)
      ab_routes    : int64[n_nodes, C, 3] exact per-class routes for rows with >=1 tie/unav
      ab_ag_num    : int64[n_nodes]
      ab_ag_den    : int64[n_nodes]
      ab_m_sum     : float64[n_nodes]
      ab_n         : int64[n_nodes]
      tot_nc       : int64[n_nodes, C] exact total class counts per node on (X, y)
    """
    N = X.shape[0]
    leaf_of = np.empty(N, np.int32)
    fold_nc = np.zeros((n_folds, n_nodes, C), np.int64)
    tot_nc = np.zeros((n_nodes, C), np.int64)
    node_visits = np.zeros(n_nodes, np.int64)

    k_hist = np.zeros((n_nodes, C, 10), np.int64)
    ab_routes = np.zeros((n_nodes, C, 3), np.int64)
    ab_ag_num = np.zeros(n_nodes, np.int64)
    ab_ag_den = np.zeros(n_nodes, np.int64)
    ab_m_sum = np.zeros(n_nodes, np.float64)
    ab_n = np.zeros(n_nodes, np.int64)

    node_evals = 0
    for i in range(N):
        yi = y[i]
        fi = fold_ids[i]
        cur = 0
        while True:
            tot_nc[cur, yi] += 1
            fold_nc[fi, cur, yi] += 1
            node_visits[cur] += 1
            if not is_int[cur]:
                leaf_of[i] = cur
                break
            node_evals += 1
            m = arity[cur]
            n_pos = 0
            n_neg = 0
            for t in range(m):
                sid = preds_mat[cur, t]
                j = sid - 1 if sid > 0 else -sid - 1
                a = X[i, edges[j, 0]]
                b = X[i, edges[j, 1]]
                if not (np.isfinite(a) and np.isfinite(b)):
                    pass
                elif a > b:
                    if sid > 0:
                        n_pos += 1
                    else:
                        n_neg += 1
                elif a < b:
                    if sid > 0:
                        n_neg += 1
                    else:
                        n_pos += 1
            s_net = n_pos - n_neg
            if s_net > 0:
                r = 1
            elif s_net < 0:
                r = 0
            else:
                r = 2

            if n_pos + n_neg == m:
                k_hist[cur, yi, n_pos] += 1
            else:
                ab_routes[cur, yi, r] += 1
                ab_n[cur] += 1
                n_act = n_pos + n_neg
                if n_act >= 2:
                    ab_ag_den[cur] += n_act * (n_act - 1) // 2
                    ab_ag_num[cur] += (n_pos * (n_pos - 1) // 2) + (
                        n_neg * (n_neg - 1) // 2
                    )
                abs_s = s_net if s_net >= 0 else -s_net
                ab_m_sum[cur] += float(abs_s) / float(m)

            go_right = (r == 1) or (r == 2 and dchild[cur] == 1)
            cur = right_ch[cur] if go_right else left_ch[cur]

    # Exact out-of-fold hierarchical Dirichlet parent-backoff posteriors
    p_oob = np.empty((n_folds, n_nodes, C), np.float64)
    pi_oob = np.empty((n_folds, C), np.float64)
    for f in range(n_folds):
        r_tot = 0.0
        for c in range(C):
            r_tot += float(tot_nc[0, c] - fold_nc[f, 0, c])
        denom0 = r_tot + float(C)
        for c in range(C):
            rc = float(tot_nc[0, c] - fold_nc[f, 0, c])
            pi_c = (rc + 1.0) / denom0
            pi_oob[f, c] = pi_c
            p_oob[f, 0, c] = pi_c
        for u in range(1, n_nodes):
            par = parent_arr[u]
            u_tot = 0.0
            for c in range(C):
                u_tot += float(tot_nc[u, c] - fold_nc[f, u, c])
            denom_u = u_tot + backoff_m
            for c in range(C):
                cu = float(tot_nc[u, c] - fold_nc[f, u, c])
                p_oob[f, u, c] = (cu + backoff_m * p_oob[f, par, c]) / denom_u

    # Out-of-fold balanced decision rule & macro-recall error
    cls_tot = np.zeros(C, np.int64)
    cls_ok = np.zeros(C, np.int64)
    node_err_cnt = np.zeros(n_nodes, np.int64)
    for i in range(N):
        yi = y[i]
        fi = fold_ids[i]
        lf = leaf_of[i]
        if C == 2:
            yhat = 1 if p_oob[fi, lf, 1] >= pi_oob[fi, 1] else 0
        else:
            best_c = 0
            best_ratio = p_oob[fi, lf, 0] / pi_oob[fi, 0]
            for c in range(1, C):
                rat = p_oob[fi, lf, c] / pi_oob[fi, c]
                if rat > best_ratio:
                    best_ratio = rat
                    best_c = c
            yhat = best_c
        cls_tot[yi] += 1
        if yhat == yi:
            cls_ok[yi] += 1
        else:
            u = lf
            while u >= 0:
                node_err_cnt[u] += 1
                u = parent_arr[u]

    rec_sum = 0.0
    n_present = 0
    if C == 2:
        rec0 = float(cls_ok[0]) / float(cls_tot[0]) if cls_tot[0] > 0 else 0.5
        rec1 = float(cls_ok[1]) / float(cls_tot[1]) if cls_tot[1] > 0 else 0.5
        err_bal_cv = 1.0 - 0.5 * (rec0 + rec1)
    else:
        for c in range(C):
            if cls_tot[c] > 0:
                rec_sum += float(cls_ok[c]) / float(cls_tot[c])
                n_present += 1
        err_bal_cv = 1.0 - (rec_sum / float(n_present)) if n_present > 0 else 1.0

    node_err = np.zeros(n_nodes, np.float64)
    for u in range(n_nodes):
        if node_visits[u] > 0:
            node_err[u] = float(node_err_cnt[u]) / float(node_visits[u])

    # Patient-weighted aligned agreement Cons_aligned EXACTLY from C-class k_hist (+ abstain)
    w_sum = 0.0
    c_sum = 0.0
    for u in range(n_nodes):
        if not is_int[u] or node_visits[u] == 0:
            continue
        m = arity[u]
        wu = float(node_visits[u])
        w_sum += wu
        if m >= 3:
            ag_num = ab_ag_num[u]
            ag_den = ab_ag_den[u]
            pair_m = m * (m - 1) // 2
            for k in range(m + 1):
                cnt = 0
                for c in range(C):
                    cnt += k_hist[u, c, k]
                if cnt > 0:
                    mk = m - k
                    ag_num += cnt * ((k * (k - 1) // 2) + (mk * (mk - 1) // 2))
                    ag_den += cnt * pair_m
            cons_u = float(ag_num) / float(ag_den) if ag_den > 0 else 0.5
            c_sum += wu * (cons_u - 0.5)
    cons_aligned = c_sum / w_sum if w_sum > 0.0 else 0.0

    return (
        err_bal_cv,
        cons_aligned,
        node_err,
        node_visits,
        node_evals,
        k_hist,
        ab_routes,
        ab_ag_num,
        ab_ag_den,
        ab_m_sum,
        ab_n,
        tot_nc,
    )


@njit(cache=True)
def eval_tree_predict_mc_nb(
    X,
    edges,
    n_nodes,
    is_int,
    arity,
    preds_mat,
    dchild,
    left_ch,
    right_ch,
    p_node,
    pi_train,
    node_path_genes,
    C,
):
    """
    Native C-class Numba prediction kernel returning full (N, C) calibrated probabilities,
    balanced multiclass decisions y_hat in {0..C-1}, and per-patient path/margin telemetry.
    """
    N = X.shape[0]
    proba = np.empty((N, C), np.float64)
    y_hat = np.empty(N, np.int64)
    path_genes = np.zeros(N, np.float64)
    path_tests = np.zeros(N, np.float64)
    path_nodes = np.zeros(N, np.float64)
    patient_hit_mt = np.zeros(N, np.bool_)
    patient_split_vote = np.zeros(N, np.bool_)
    patient_min_margin = np.ones(N, np.float64)
    patient_sum_margin = np.zeros(N, np.float64)

    tot_ne = 0
    tot_pe = 0
    tot_pt = 0
    tot_pu = 0
    tot_ru = 0

    for i in range(N):
        cur = 0
        pt_i = 0.0
        pn_i = 0.0
        min_m = 1.0
        sum_m = 0.0
        hit_mt = False
        sp_v = False
        while is_int[cur]:
            m = arity[cur]
            tot_ne += 1
            tot_pe += m
            pt_i += float(m)
            pn_i += 1.0
            if m >= 3:
                hit_mt = True
            s_net = 0
            for t in range(m):
                sid = preds_mat[cur, t]
                j = sid - 1 if sid > 0 else -sid - 1
                a = X[i, edges[j, 0]]
                b = X[i, edges[j, 1]]
                if not (np.isfinite(a) and np.isfinite(b)):
                    tot_pu += 1
                elif a == b:
                    tot_pt += 1
                elif a > b:
                    s_net += 1 if sid > 0 else -1
                else:
                    s_net += -1 if sid > 0 else 1
            abs_s = s_net if s_net >= 0 else -s_net
            marg = float(abs_s) / float(m)
            if marg < min_m:
                min_m = marg
            sum_m += marg
            if m >= 3 and abs_s > 0 and abs_s < m:
                sp_v = True
            if s_net > 0:
                cur = right_ch[cur]
            elif s_net < 0:
                cur = left_ch[cur]
            else:
                tot_ru += 1
                cur = right_ch[cur] if dchild[cur] == 1 else left_ch[cur]

        for c in range(C):
            proba[i, c] = p_node[cur, c]
        if C == 2:
            y_hat[i] = 1 if proba[i, 1] >= pi_train[1] else 0
        else:
            best_c = 0
            best_ratio = proba[i, 0] / pi_train[0]
            for c in range(1, C):
                rat = proba[i, c] / pi_train[c]
                if rat > best_ratio:
                    best_ratio = rat
                    best_c = c
            y_hat[i] = best_c

        path_genes[i] = float(node_path_genes[cur])
        path_tests[i] = pt_i
        path_nodes[i] = pn_i
        patient_hit_mt[i] = hit_mt
        patient_split_vote[i] = sp_v
        patient_min_margin[i] = min_m
        patient_sum_margin[i] = sum_m / pn_i if pn_i > 0.0 else 1.0

    return (
        proba,
        y_hat,
        path_genes,
        path_tests,
        path_nodes,
        patient_hit_mt,
        patient_split_vote,
        patient_min_margin,
        patient_sum_margin,
        tot_ne,
        tot_pe,
        tot_pt,
        tot_pu,
        tot_ru,
    )


def khist_exact_stats_mc(k_hist, ab_routes, ab_ag_num, ab_ag_den, ab_m_sum, ab_n, m):
    """
    Native C-class exact reconstruction of route counts R[C, 3], symmetric RMCT
    agreement Cons, mean vote margin, and total exposure from k_hist[C, m+1] (+ abstain).
    """
    C = k_hist.shape[0]
    R = np.array(ab_routes, dtype=np.int64).copy()
    ag_num = int(ab_ag_num)
    ag_den = int(ab_ag_den)
    m_sum = float(ab_m_sum)
    exp_tot = int(ab_n)
    pair_m = m * (m - 1) // 2

    for k in range(m + 1):
        cnt = int(k_hist[:, k].sum())
        if cnt == 0:
            continue
        exp_tot += cnt
        s_net = 2 * k - m
        if s_net > 0:
            r = 1
        elif s_net < 0:
            r = 0
        else:
            r = 2
        for c in range(C):
            R[c, r] += int(k_hist[c, k])
        m_sum += float(cnt) * (float(abs(s_net)) / float(m))
        if m >= 2:
            mk = m - k
            ag_num += cnt * ((k * (k - 1) // 2) + (mk * (mk - 1) // 2))
            ag_den += cnt * pair_m

    cons = float(ag_num) / float(ag_den) if ag_den > 0 else (1.0 if m == 1 else np.nan)
    mean_margin = m_sum / float(exp_tot) if exp_tot > 0 else np.nan
    return dict(R=R, cons=cons, mean_margin=mean_margin, exposure=exp_tot)


# ---------------------------------------------------------------------------
# Strongly Typed C-Class SplitNode & EvoIndividual
# ---------------------------------------------------------------------------


def _dedup_by_uid(pop_a, pop_b):
    seen = set()
    out = []
    for ind in pop_a:
        if ind.uid not in seen:
            seen.add(ind.uid)
            out.append(ind)
    for ind in pop_b:
        if ind.uid not in seen:
            seen.add(ind.uid)
            out.append(ind)
    return out


class SplitNode:
    """Immutable-when-exposed internal split node with native C-class k-histogram bookkeeping."""

    __slots__ = (
        "preds",
        "default_child",
        "n_classes",
        "k_hist",
        "ab_routes",
        "ab_ag_num",
        "ab_ag_den",
        "ab_m_sum",
        "ab_n",
        "node_exposure",
    )

    def __init__(self, preds, default_child=0, n_classes=2):
        self.preds = tuple(int(s) for s in preds)
        self.default_child = int(default_child)
        self.n_classes = int(n_classes)
        m = len(self.preds)
        self.k_hist = np.zeros((self.n_classes, m + 1), dtype=np.int64)
        self.ab_routes = np.zeros((self.n_classes, 3), dtype=np.int64)
        self.ab_ag_num = 0
        self.ab_ag_den = 0
        self.ab_m_sum = 0.0
        self.ab_n = 0
        self.node_exposure = 0

    def clone_fresh_structure(self):
        return SplitNode(self.preds, self.default_child, self.n_classes)

    def clone_with_stats(self):
        sn = SplitNode(self.preds, self.default_child, self.n_classes)
        sn.k_hist = self.k_hist.copy()
        sn.ab_routes = self.ab_routes.copy()
        sn.ab_ag_num = int(self.ab_ag_num)
        sn.ab_ag_den = int(self.ab_ag_den)
        sn.ab_m_sum = float(self.ab_m_sum)
        sn.ab_n = int(self.ab_n)
        sn.node_exposure = int(self.node_exposure)
        return sn

    def khist_stats(self):
        return khist_exact_stats_mc(
            self.k_hist,
            self.ab_routes,
            self.ab_ag_num,
            self.ab_ag_den,
            self.ab_m_sum,
            self.ab_n,
            len(self.preds),
        )

    def nbytes_stats(self):
        return int(
            self.k_hist.nbytes + self.ab_routes.nbytes + 32 + 4 * len(self.preds)
        )


class Individual:
    """
    Strongly typed native C-class RXA tree individual with exact prospective
    exposure stats AND stamped fitness memory.
    """

    __slots__ = (
        "uid",
        "created_cohort",
        "n_classes",
        "exposure",
        "nodes",
        "leaf_counts",
        "fitness_history",
        "exact_flag",
        "_cur_cohort",
        "_cur_fit",
        "_cur_fit_blk",
        "_cur_pen",
        "_cur_err",
        "_cur_cons",
        "_cur_mem_weight",
        "_cur_mem_score",
        "_cur_w_mem_frac",
        "_cur_node_err",
        "_cur_node_visits",
        "_cur_nid_list",
    )

    def __init__(self, uid, created_cohort, nodes, n_classes=2):
        self.uid = int(uid)
        self.created_cohort = int(created_cohort)
        self.n_classes = int(n_classes)
        self.exposure = 0
        self.nodes = dict(nodes)
        self.leaf_counts = {
            nid: np.zeros(self.n_classes, dtype=np.float64)
            for nid in self.all_node_ids()
        }
        self.fitness_history = []
        self.exact_flag = "EXACT_PROSP"
        self._clear_transient()

    def _clear_transient(self):
        self._cur_cohort = -1
        self._cur_fit = float("inf")
        self._cur_fit_blk = float("inf")
        self._cur_pen = 0.0          # tether penalty included in _cur_fit / _cur_fit_blk (never stored in the fitness stamps)
        self._cur_err = 1.0
        self._cur_cons = 0.0
        self._cur_mem_weight = 0.0
        self._cur_mem_score = 0.0
        self._cur_w_mem_frac = 0.0
        self._cur_node_err = None
        self._cur_node_visits = None
        self._cur_nid_list = None

    def structure_signature(self):
        """Canonical hashable structural signature for distinct-evaluation counting."""
        return tuple(
            (int(nid), tuple(self.nodes[nid].preds), int(self.nodes[nid].default_child))
            for nid in sorted(self.nodes.keys())
        )

    def all_node_ids(self):
        res = []
        stack = [0]
        while stack:
            nid = stack.pop(0)
            res.append(nid)
            if nid in self.nodes:
                stack.append(2 * nid + 1)
                stack.append(2 * nid + 2)
        res.sort()
        return res

    def leaf_ids(self):
        return [nid for nid in self.all_node_ids() if nid not in self.nodes]

    def n_internal(self):
        return len(self.nodes)

    def max_depth(self):
        if not self.nodes:
            return 0
        return max((nid + 1).bit_length() for nid in self.nodes)

    def clone_fresh(self, new_uid, cohort_k):
        new_nodes = {nid: sn.clone_fresh_structure() for nid, sn in self.nodes.items()}
        return Individual(new_uid, cohort_k, new_nodes, n_classes=self.n_classes)

    def clone_exact(self):
        ind = Individual(
            self.uid,
            self.created_cohort,
            {nid: sn.clone_with_stats() for nid, sn in self.nodes.items()},
            n_classes=self.n_classes,
        )
        ind.exposure = int(self.exposure)
        ind.leaf_counts = {nid: arr.copy() for nid, arr in self.leaf_counts.items()}
        ind.fitness_history = [dict(h) for h in self.fitness_history]
        ind.exact_flag = self.exact_flag
        ind._cur_cohort = self._cur_cohort
        ind._cur_fit = self._cur_fit
        ind._cur_fit_blk = self._cur_fit_blk
        ind._cur_pen = self._cur_pen
        ind._cur_err = self._cur_err
        ind._cur_cons = self._cur_cons
        ind._cur_mem_weight = self._cur_mem_weight
        ind._cur_mem_score = self._cur_mem_score
        ind._cur_w_mem_frac = self._cur_w_mem_frac
        ind._cur_node_err = (
            None if self._cur_node_err is None else self._cur_node_err.copy()
        )
        ind._cur_node_visits = (
            None if self._cur_node_visits is None else self._cur_node_visits.copy()
        )
        ind._cur_nid_list = (
            None if self._cur_nid_list is None else list(self._cur_nid_list)
        )
        return ind

    def stamped_memory_stats(self, cohort_k, mem_decay, require_prospective=False):
        w_sum = 0.0
        wf_sum = 0.0
        n_past = 0
        for h in self.fitness_history:
            j = int(h["cohort"])
            if j >= cohort_k:
                continue
            assert (
                j >= self.created_cohort
            ), f"Fictitious history detected: stamp cohort {j} < created_cohort {self.created_cohort}"
            if require_prospective and not h.get("is_prospective", False):
                continue
            age = cohort_k - j
            wj = float(h["n_block"]) * (float(mem_decay) ** age)
            w_sum += wj
            wf_sum += wj * float(h["fit_blk"])
            n_past += 1
        if w_sum <= 0.0:
            return 0.0, 0.0, 0
        return w_sum, wf_sum / w_sum, n_past

    def flatten(self):
        nids = self.all_node_ids()
        idx_map = {nid: i for i, nid in enumerate(nids)}
        n_nodes = len(nids)
        is_int = np.zeros(n_nodes, dtype=np.bool_)
        arity = np.zeros(n_nodes, dtype=np.int32)
        preds_mat = np.zeros((n_nodes, 9), dtype=np.int32)
        dchild = np.zeros(n_nodes, dtype=np.int32)
        left_ch = np.full(n_nodes, -1, dtype=np.int32)
        right_ch = np.full(n_nodes, -1, dtype=np.int32)
        parent_arr = np.full(n_nodes, -1, dtype=np.int32)

        for i, nid in enumerate(nids):
            if nid > 0:
                parent_arr[i] = idx_map[(nid - 1) // 2]
            if nid in self.nodes:
                sn = self.nodes[nid]
                is_int[i] = True
                m = len(sn.preds)
                arity[i] = m
                for t in range(m):
                    preds_mat[i, t] = sn.preds[t]
                dchild[i] = sn.default_child
                left_ch[i] = idx_map[2 * nid + 1]
                right_ch[i] = idx_map[2 * nid + 2]

        return (
            nids,
            idx_map,
            n_nodes,
            is_int,
            arity,
            preds_mat,
            dchild,
            left_ch,
            right_ch,
            parent_arr,
        )

    def compute_posteriors(self, backoff_m=2.0):
        """Hierarchical Dirichlet parent-backoff posteriors (n_nodes, C) and pi_train[C]."""
        C = self.n_classes
        nids = self.all_node_ids()
        r = self.leaf_counts.get(0, np.zeros(C, dtype=np.float64))
        pi_tr = (r + 1.0) / (float(r.sum()) + float(C))
        p_map = {0: pi_tr.copy()}
        for nid in nids:
            if nid == 0:
                continue
            par = (nid - 1) // 2
            nc = self.leaf_counts.get(nid, np.zeros(C, dtype=np.float64))
            n_i = float(nc.sum())
            p_map[nid] = (nc + backoff_m * p_map[par]) / (n_i + backoff_m)
        return p_map, pi_tr

    def verify_invariants(self, depth_cap, n_edges):
        C = self.n_classes
        nids = self.all_node_ids()
        nid_set = set(nids)
        assert set(self.nodes.keys()).issubset(
            nid_set
        ), "Orphan internal node detected!"
        assert (
            set(self.leaf_counts.keys()) == nid_set
        ), "leaf_counts keys mismatch reachable nodes!"

        for nid, sn in self.nodes.items():
            depth = (nid + 1).bit_length()
            assert depth <= depth_cap, f"Depth cap violated: {depth} > {depth_cap}"
            m = len(sn.preds)
            assert m in (1, 3, 5, 7, 9), f"Invalid arity {m}"
            assert sn.default_child in (
                0,
                1,
            ), f"Invalid default_child {sn.default_child}"
            unsigned = [abs(s) for s in sn.preds]
            assert len(set(unsigned)) == m, f"Duplicate unsigned pair in node {nid}"
            for u in unsigned:
                assert 1 <= u <= n_edges, f"Pair id out of bounds: {u}"
            assert sn.k_hist.shape == (
                C,
                m + 1,
            ), f"k_hist shape {sn.k_hist.shape} != {(C, m+1)}"
            assert sn.ab_routes.shape == (
                C,
                3,
            ), f"ab_routes shape {sn.ab_routes.shape} != {(C, 3)}"

        for nid in nids:
            assert self.leaf_counts[nid].shape == (
                C,
            ), f"leaf_counts[{nid}] shape mismatch"

        root_sum = int(round(float(self.leaf_counts[0].sum())))
        assert (
            root_sum == self.exposure
        ), f"Root count {root_sum} != exposure {self.exposure}"
        for nid, sn in self.nodes.items():
            par_nc = self.leaf_counts[nid]
            l_nc = self.leaf_counts[2 * nid + 1]
            r_nc = self.leaf_counts[2 * nid + 2]
            assert np.allclose(
                par_nc, l_nc + r_nc, atol=1e-9
            ), f"Count conservation failed at node {nid}"
            kh_sum = int(sn.k_hist.sum() + sn.ab_routes.sum())
            assert kh_sum == sn.node_exposure
            assert sn.node_exposure == int(round(float(par_nc.sum())))
            assert sn.ab_n == int(sn.ab_routes.sum())

        prev_c = -1
        hist_n_sum = 0
        for h in self.fitness_history:
            c = int(h["cohort"])
            nb = int(h["n_block"])
            assert (
                c >= self.created_cohort
            ), f"Fictitious stamp cohort {c} < created {self.created_cohort}"
            assert c > prev_c, f"Non-increasing stamp cohort {c} <= {prev_c}"
            assert nb > 0, f"Non-positive n_block {nb}"
            assert math.isfinite(
                float(h["fit_blk"])
            ), "Non-finite fit_blk in stamped history"
            prev_c = c
            hist_n_sum += nb
        assert (
            hist_n_sum == self.exposure
        ), f"Stamped n_block sum {hist_n_sum} != exposure {self.exposure}"


# ---------------------------------------------------------------------------
# Evolutionary relational tree learner
# ---------------------------------------------------------------------------


class IERMTLearner:
    """
    Evolutionary learner of one relational multi-test tree, updated block by block.

    Modes: 'cold_start' (Restart), 'cold_replay' (Restart+Replay), 'persistent_memory' (Persist)
    and 'persistent_memory_replay' (iERMT). 'persistent' keeps the population without
    stamps. Every mode keeps the decayed pair table that nominates relations.
    """

    VALID_MODES = (
        "cold_start",
        "cold_replay",
        "persistent",
        "persistent_memory",
        "persistent_memory_replay",
    )
    VALID_STAMP_MODES = ("selection_cv", "prospective_unseen")

    arities = (1, 3, 5)
    group_folds = None  # optional fold ids of the evaluation rows (grouped patients)
    groups = None  # optional group ids of the incoming rows
    patience = None  # generations without improvement before stopping
    min_gen = 500  # never stop earlier than this when patience is set

    def __init__(
        self,
        mode="persistent_memory",
        P=400,
        n_classes=None,
        pop_size=50,
        n_gen=30,
        elitism=2,
        K_pool=256,
        depth_cap=8,
        alpha_size=0.008,
        lambda_agree=0.02,
        decay=0.8,
        memory_w=0.6,
        archive_q=2,
        mem_decay=0.8,
        stamp_mode="selection_cv",
        plateau_tol=None,
        plateau_patience=15,
        plateau_warmup=15,
        p_cx=0.25,
        node_bias="lower_err",
        replay_cap=64,
        backoff_m=2.0,
        n_cv_folds=3,
        min_leaf_init=4,
        seed=42001,
        carry_pairs=True,
        use_stamps=None,
        use_archive=None,
        leaf_decay=1.0,
        warm_max_steps=4,
        tether=0.0,
        keep_margin=None,
    ):
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; valid modes: {sorted(self.VALID_MODES)}")
        if stamp_mode not in self.VALID_STAMP_MODES:
            raise ValueError(f"Unknown stamp_mode {stamp_mode!r}; valid: {sorted(self.VALID_STAMP_MODES)}")
        if node_bias not in ("lower_err", "uniform"):
            raise ValueError(f"node_bias must be 'lower_err' or 'uniform', got {node_bias!r}")
        if not 0.0 < float(mem_decay) <= 1.0:
            raise ValueError(f"mem_decay must be in (0, 1], got {mem_decay}")
        if not 1 <= int(archive_q) <= int(pop_size):
            raise ValueError(f"archive_q must be in [1, pop_size], got {archive_q} (pop_size {pop_size})")

        self.mode = str(mode)
        self.stamp_mode = str(stamp_mode)
        self.use_persistence = self.mode in (
            "persistent",
            "persistent_memory",
            "persistent_memory_replay",
        )
        self.use_memory = self.mode in ("persistent_memory", "persistent_memory_replay")
        self.use_replay = self.mode in ("cold_replay", "persistent_memory_replay")
        # Transfer flags. By default stamps and archive follow use_memory,
        # the pair table is carried, stored counts are not decayed.
        if not 0.0 <= float(leaf_decay) <= 1.0:
            raise ValueError(f"leaf_decay must be in [0, 1], got {leaf_decay}")
        self.carry_pairs = bool(carry_pairs)
        self._use_stamps = None if use_stamps is None else bool(use_stamps)
        self._use_archive = None if use_archive is None else bool(use_archive)
        self.leaf_decay = float(leaf_decay)
        self.warm_max_steps = int(warm_max_steps)
        # EXPERIMENTAL, default off. tether > 0 adds  tether * (1 - fraction of the tests of the tree deployed before this update that the
        # evaluated tree still contains)  to its fitness: a continuity-regularised warm start that uses only the received tree (declared state L1).
        if float(tether) < 0.0:
            raise ValueError(f"tether must be >= 0, got {tether}")
        self.tether = float(tether)
        self._tether_ref = None
        # EXPERIMENTAL conservative-replacement control, default off (None). keep_margin = m >= 0: after the evolution of an update the tree received
        # from the previous update stays deployed unless the best evolved tree beats it by at least m in the combined fitness of the current block,
        # evaluated on the same data and folds (the received tree is evaluated in generation 0 of the same update).
        self.keep_margin = None if keep_margin is None else float(keep_margin)
        if self.keep_margin is not None and self.keep_margin < 0.0:
            raise ValueError(f"keep_margin must be None or >= 0, got {keep_margin}")
        self._recv_uid = self._recv_fit = self._recv_obj = None
        self.last_kept_received = self.last_keep_gap = None
        self.last_warm_filled = 0
        self.last_warm_fallback = 0

        self.P = int(P)
        self.n_classes = None if n_classes is None else int(n_classes)
        if self.n_classes is not None and self.n_classes < 2:
            raise ValueError(f"n_classes must be >= 2, got {self.n_classes}")
        self.pop_size = int(pop_size)
        self.n_gen = int(n_gen)
        self.elitism = int(elitism)
        self.K_pool = int(K_pool)
        self.depth_cap = int(depth_cap)
        self.alpha_size = float(alpha_size)
        self.lambda_agree = float(lambda_agree)
        self.decay = float(decay)
        self.memory_w = float(memory_w)
        self.archive_q = int(archive_q)
        self.mem_decay = float(mem_decay)
        self.plateau_tol = None if plateau_tol is None else float(plateau_tol)
        self.plateau_patience = int(plateau_patience)
        self.plateau_warmup = int(plateau_warmup)
        self.p_cx = float(p_cx)
        self.node_bias = str(node_bias)
        self.replay_cap = int(replay_cap)
        self.backoff_m = float(backoff_m)
        self.n_cv_folds = int(n_cv_folds)
        self.min_leaf_init = int(min_leaf_init)
        self.seed = int(seed)

        self.k = 0
        self._next_uid = 1
        self._edges_cache = None
        self.H = None
        self.population = []
        self.archive_uids = []
        self.deployed = None

        self.replay_ranks = None  # uint16[B, P]
        self.replay_y = None  # uint8[B]

        # Exact evaluation, distinct-eval, early-stop & turnover telemetry
        self.total_ind_evals = 0
        self.total_distinct_evals = 0
        self.total_row_routings = 0
        self.total_node_evals = 0
        self.last_step_ind_evals = 0
        self.last_step_distinct_evals = 0
        self.last_step_row_routings = 0
        self.last_step_node_evals = 0
        self.last_actual_gen = 0
        self.last_stopped_early = False
        self.last_archive_size = 0
        self.last_archive_survived_frac = float("nan")
        self.last_deployed_from_archive = 0.0
        self.last_pop_prior_frac = 0.0
        self.n_deployed_changes = 0
        self.event_log = []

    @property
    def use_stamps(self):
        return self.use_memory if self._use_stamps is None else self._use_stamps

    @property
    def use_archive(self):
        return self.use_memory if self._use_archive is None else self._use_archive

    @staticmethod
    def _tests_of(ind):
        """Set of signed pair ids (the tests) used by the nodes of a tree."""
        return {int(p) for sn in ind.nodes.values() for p in sn.preds}

    def _decay_counts(self):
        """Option leaf_decay < 1: shrink the stored aggregate counts (leaf_counts, k_hist and node statistics)."""
        f = self.leaf_decay
        for ind in self.population:
            ind.exposure = ind.exposure * f
            for nid, arr in ind.leaf_counts.items():
                ind.leaf_counts[nid] = arr * f
            for sn in ind.nodes.values():
                sn.k_hist = sn.k_hist * f
                sn.ab_routes = sn.ab_routes * f
                sn.ab_ag_num *= f
                sn.ab_ag_den *= f
                sn.ab_m_sum *= f
                sn.ab_n *= f
                sn.node_exposure *= f

    def _warm_start_population(self, rng, X_eval, y_eval, edges, pool_sids, cohort_k):
        """Fill a received partial population (e.g. one tree) up to pop_size.

        The received trees stay unchanged (elite candidates); the missing slots are variants made by the existing
        mutation and crossover operators (1..warm_max_steps mutation steps from a received/variant tree), deduplicated
        by structure signature against everything already in the population. If the operators cannot produce enough
        distinct variants within a bounded number of attempts, the rest is filled by the ordinary random initialiser.
        Only called when 0 < len(population) < pop_size, which happens only when a level below L2 is received.
        """
        pop = list(self.population)
        sigs = {ind.structure_signature() for ind in pop}
        base = list(pop)
        need = self.pop_size - len(pop)
        tries, limit = 0, 200 * need
        while len(pop) < self.pop_size and tries < limit:
            tries += 1
            if len(pop) > 1 and rng.random() < self.p_cx:
                a, b = rng.choice(len(pop), 2, replace=False)
                child = self._crossover(rng, pop[int(a)], pop[int(b)], cohort_k)
            else:
                child = base[int(rng.integers(0, len(base)))]
                for _ in range(int(rng.integers(1, self.warm_max_steps + 1))):
                    child = self._mutate(rng, child, pool_sids, cohort_k)
            sig = child.structure_signature()
            if sig in sigs:
                continue
            sigs.add(sig)
            pop.append(child)
        self.last_warm_filled = len(pop) - len(self.population)
        fb = 0
        while len(pop) < self.pop_size:
            pop.append(self._init_one_individual(rng, X_eval, y_eval, edges, pool_sids, cohort_k))
            fb += 1
        self.last_warm_fallback = fb
        return pop

    def _get_edges(self):
        if self._edges_cache is None:
            self._edges_cache = upper_tri_edges(self.P)
        return self._edges_cache

    def _alloc_uid(self):
        u = self._next_uid
        self._next_uid += 1
        return u

    def _sample_pairs(self, rng, pool_sids, m, exclude_unsigned=None):
        K = len(pool_sids)
        excl = set() if exclude_unsigned is None else set(exclude_unsigned)
        chosen = []
        chosen_u = set(excl)
        tries = 0
        while len(chosen) < m and tries < 200:
            tries += 1
            idx = int((rng.random() ** 1.8) * K)
            if idx >= K:
                idx = K - 1
            sid = int(pool_sids[idx])
            u = abs(sid)
            if u not in chosen_u:
                chosen_u.add(u)
                chosen.append(sid)
        if len(chosen) < m:
            for sid in pool_sids:
                s = int(sid)
                u = abs(s)
                if u not in chosen_u:
                    chosen_u.add(u)
                    chosen.append(s)
                    if len(chosen) == m:
                        break
        return tuple(chosen)

    def _init_one_individual(self, rng, X, y, edges, pool_sids, cohort_k):
        C = self.n_classes
        if C == 2:
            d_target = int(rng.choice([1, 2, 3, 4], p=[0.25, 0.35, 0.25, 0.15]))
        else:
            min_d = max(2, int(math.ceil(math.log2(C))))
            choices = [min(self.depth_cap, min_d + off) for off in (0, 1, 2, 3)]
            d_target = int(rng.choice(choices, p=[0.25, 0.35, 0.25, 0.15]))
        d_target = min(d_target, self.depth_cap)
        nodes = {}
        N = len(y)
        min_leaf = self.min_leaf_init

        def build(nid, depth, idx):
            if depth >= d_target or len(idx) < 2 * min_leaf:
                return
            ys = y[idx]
            if C == 2:
                n0 = int((ys == 0).sum())
                n1 = len(ys) - n0
                if n0 == 0 or n1 == 0:
                    return
            else:
                cls_cnts = np.bincount(ys, minlength=C)
                if int((cls_cnts > 0).sum()) < 2:
                    return
            m = int(rng.choice(self.arities))
            best_preds = None
            best_g = -1.0
            best_dc = 0
            best_go_r = None
            X_sub = X[idx]
            n_trials = 4 if C == 2 else 6
            for _ in range(n_trials):
                preds = self._sample_pairs(rng, pool_sids, m)
                if len(preds) != m:
                    continue
                routes, *_ = eval_single_rxa_routes_margin_nb(
                    X_sub, edges, np.asarray(preds, dtype=np.int32)
                )
                R = np.zeros((C, 3), dtype=np.int64)
                for rc in (0, 1, 2):
                    mk = routes == rc
                    if mk.any():
                        if C == 2:
                            R[0, rc] = int((ys[mk] == 0).sum())
                            R[1, rc] = int((ys[mk] == 1).sum())
                        else:
                            R[:, rc] = np.bincount(ys[mk], minlength=C)
                g, el, dc = balanced_gini_gain_mc(R, min_child_rows=min_leaf)
                if el and g > best_g + 1e-12:
                    best_g = g
                    best_preds = preds
                    best_dc = int(dc)
                    best_go_r = (routes == 1) | ((routes == 2) & (best_dc == 1))
            if best_preds is None:
                if nid == 0:
                    preds = self._sample_pairs(
                        rng, pool_sids, int(rng.choice(self.arities))
                    )
                    nodes[0] = SplitNode(preds, 0, n_classes=C)
                return
            nodes[nid] = SplitNode(best_preds, best_dc, n_classes=C)
            build(2 * nid + 1, depth + 1, idx[~best_go_r])
            build(2 * nid + 2, depth + 1, idx[best_go_r])

        build(0, 0, np.arange(N, dtype=np.int32))
        if not nodes:
            preds = self._sample_pairs(rng, pool_sids, int(rng.choice(self.arities)))
            nodes[0] = SplitNode(preds, 0, n_classes=C)
        return Individual(self._alloc_uid(), cohort_k, nodes, n_classes=C)

    def _compute_prospective_unseen_fit(self, ind, X_blk, y_blk, edges):
        """
        Prospective block fitness on unseen arriving block (X_blk, y_blk),
        using `ind`'s FROZEN pre-update posteriors (exposure strictly from cohorts < cohort_k).
        Zero selection bias on cohort_k.
        """
        C = self.n_classes
        (
            nids,
            _,
            n_nodes,
            is_int,
            arity,
            preds_mat,
            dchild,
            left_ch,
            right_ch,
            _,
        ) = ind.flatten()
        p_map, pi_tr = ind.compute_posteriors(self.backoff_m)
        p_node = np.array([p_map[nid] for nid in nids], dtype=np.float64)
        dummy_pg = np.zeros(n_nodes, dtype=np.int32)
        proba, y_hat, *_ = eval_tree_predict_mc_nb(
            X_blk,
            edges,
            n_nodes,
            is_int,
            arity,
            preds_mat,
            dchild,
            left_ch,
            right_ch,
            p_node,
            pi_tr,
            dummy_pg,
            C,
        )
        # Macro recall on unseen arriving block
        rec_sum = 0.0
        n_pres = 0
        for c in range(C):
            mc = y_blk == c
            cnt = int(mc.sum())
            if cnt > 0:
                rec_sum += float((y_hat[mc] == c).sum()) / float(cnt)
                n_pres += 1
        err_prosp = 1.0 - (rec_sum / float(n_pres)) if n_pres > 0 else 1.0
        # Use node agreement from existing prospective k_hist (pre-update) or 0.0
        cons_vals = []
        for sn in ind.nodes.values():
            if len(sn.preds) >= 3 and sn.node_exposure > 0:
                st = sn.khist_stats()
                if math.isfinite(st["cons"]):
                    cons_vals.append(st["cons"] - 0.5)
        cons_pre = float(np.mean(cons_vals)) if cons_vals else 0.0
        return float(
            err_prosp
            + self.alpha_size * float(ind.n_internal())
            - self.lambda_agree * cons_pre
        )

    def _evaluate_matched_exposure(
        self,
        ind,
        X_eval,
        y_eval,
        fold_ids,
        edges,
        cohort_k,
        n_cur_block,
        seen_sigs=None,
    ):
        C = self.n_classes
        (
            nids,
            _,
            n_nodes,
            is_int,
            arity,
            preds_mat,
            dchild,
            left_ch,
            right_ch,
            parent_arr,
        ) = ind.flatten()
        (
            err_bal_cv,
            cons_aligned,
            node_err,
            node_visits,
            node_evals,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
        ) = eval_tree_cv_mc_nb(
            X_eval,
            y_eval,
            fold_ids,
            self.n_cv_folds,
            edges,
            n_nodes,
            is_int,
            arity,
            preds_mat,
            dchild,
            left_ch,
            right_ch,
            parent_arr,
            self.backoff_m,
            C,
        )
        fit_blk = float(
            err_bal_cv
            + self.alpha_size * float(ind.n_internal())
            - self.lambda_agree * cons_aligned
        )

        if self.use_stamps:
            req_prosp = self.stamp_mode == "prospective_unseen"
            w_mem, m_score, _ = ind.stamped_memory_stats(
                cohort_k, self.mem_decay, require_prospective=req_prosp
            )
            if w_mem > 0.0:
                w_cur = float(n_cur_block)
                fit_comb = (w_cur * fit_blk + w_mem * m_score) / (w_cur + w_mem)
                w_mem_frac = w_mem / (w_cur + w_mem)
            else:
                fit_comb = fit_blk
                w_mem_frac = 0.0
        else:
            w_mem = 0.0
            m_score = 0.0
            w_mem_frac = 0.0
            fit_comb = fit_blk

        ind._cur_cohort = int(cohort_k)
        ind._cur_fit_blk = float(fit_blk)
        ind._cur_fit = float(fit_comb)
        ind._cur_pen = 0.0
        ind._cur_err = float(err_bal_cv)
        ind._cur_cons = float(cons_aligned)
        ind._cur_mem_weight = float(w_mem)
        ind._cur_mem_score = float(m_score)
        ind._cur_w_mem_frac = float(w_mem_frac)
        ind._cur_node_err = node_err
        ind._cur_node_visits = node_visits
        ind._cur_nid_list = nids

        self.total_ind_evals += 1
        self.total_row_routings += int(len(y_eval))
        self.total_node_evals += int(node_evals)
        self.last_step_ind_evals += 1
        self.last_step_row_routings += int(len(y_eval))
        self.last_step_node_evals += int(node_evals)
        if seen_sigs is not None:
            sig = ind.structure_signature()
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                self.total_distinct_evals += 1
                self.last_step_distinct_evals += 1
        if self._tether_ref:
            pen = self.tether * (1.0 - len(self._tests_of(ind) & self._tether_ref) / len(self._tether_ref))
            ind._cur_fit += pen
            ind._cur_fit_blk += pen
            ind._cur_pen = pen
            fit_comb += pen
        if self._recv_uid is not None and ind.uid == self._recv_uid and self._recv_fit is None:
            self._recv_fit = float(ind._cur_fit)                  # generation-0 evaluation: same X_eval, y_eval and folds as every other tree
            self._recv_obj = copy.deepcopy(ind)                   # received tree with its pre-update counts and generation-0 evaluation state
        return fit_comb

    def _accumulate_prospective_exposure(
        self, ind, X_blk, y_blk, edges, cohort_k, prosp_fit_map=None
    ):
        C = self.n_classes
        (
            nids,
            _,
            n_nodes,
            is_int,
            arity,
            preds_mat,
            dchild,
            left_ch,
            right_ch,
            parent_arr,
        ) = ind.flatten()
        dummy_folds = np.zeros(len(y_blk), dtype=np.int32)
        (
            _,
            _,
            _,
            _,
            _,
            k_hist_b,
            ab_r_b,
            ab_an_b,
            ab_ad_b,
            ab_ms_b,
            ab_n_b,
            tot_nc_b,
        ) = eval_tree_cv_mc_nb(
            X_blk,
            y_blk,
            dummy_folds,
            1,
            edges,
            n_nodes,
            is_int,
            arity,
            preds_mat,
            dchild,
            left_ch,
            right_ch,
            parent_arr,
            self.backoff_m,
            C,
        )
        for i, nid in enumerate(nids):
            if nid not in ind.leaf_counts:
                ind.leaf_counts[nid] = np.zeros(C, dtype=np.float64)
            ind.leaf_counts[nid] += tot_nc_b[i].astype(np.float64)
            if nid in ind.nodes:
                sn = ind.nodes[nid]
                m = len(sn.preds)
                sn.k_hist += k_hist_b[i, :, : m + 1]
                sn.ab_routes += ab_r_b[i]
                sn.ab_ag_num += int(ab_an_b[i])
                sn.ab_ag_den += int(ab_ad_b[i])
                sn.ab_m_sum += float(ab_ms_b[i])
                sn.ab_n += int(ab_n_b[i])
                sn.node_exposure += int(tot_nc_b[i].sum())

        ind.exposure += int(len(y_blk))
        # Determine stamped fitness value
        if (
            self.stamp_mode == "prospective_unseen"
            and prosp_fit_map is not None
            and ind.uid in prosp_fit_map
        ):
            stamp_fit = float(prosp_fit_map[ind.uid])
            is_prosp = True
        else:
            stamp_fit = float(ind._cur_fit_blk - ind._cur_pen)          # the tether penalty steers the search only, it is not a property of the tree
            is_prosp = False

        ind.fitness_history.append(
            dict(
                cohort=int(cohort_k),
                n_block=int(len(y_blk)),
                fit_blk=stamp_fit,
                fit_comb=float(ind._cur_fit - ind._cur_pen),
                err_bal_cv=float(ind._cur_err),
                cons_aligned=float(ind._cur_cons),
                exposure_after=int(ind.exposure),
                is_prospective=bool(is_prosp),
            )
        )

    def _pick_node_weighted(self, rng, ind, candidates):
        if (
            len(candidates) == 1
            or self.node_bias == "uniform"
            or ind._cur_nid_list is None
        ):
            return int(candidates[int(rng.integers(0, len(candidates)))])
        idx_map = {nid: i for i, nid in enumerate(ind._cur_nid_list)}
        weights = np.empty(len(candidates), dtype=np.float64)
        for k, nid in enumerate(candidates):
            depth = (nid + 1).bit_length()
            i = idx_map.get(nid, -1)
            err = (
                float(ind._cur_node_err[i])
                if (i >= 0 and ind._cur_node_err is not None)
                else 0.25
            )
            weights[k] = float(depth) * (0.20 + err)
        s = float(weights.sum())
        if s <= 0.0 or not math.isfinite(s):
            return int(candidates[int(rng.integers(0, len(candidates)))])
        probs = weights / s
        return int(candidates[int(rng.choice(len(candidates), p=probs))])

    def _tournament_select(self, rng, pop, tsize=3):
        n = len(pop)
        best = None
        for _ in range(tsize):
            c = pop[int(rng.integers(0, n))]
            if best is None or c._cur_fit < best._cur_fit - 1e-12:
                best = c
        return best

    def _crossover(self, rng, p1, p2, cohort_k):
        C = self.n_classes
        child = p1.clone_fresh(self._alloc_uid(), cohort_k)
        int1 = sorted(child.nodes.keys())
        int2 = sorted(p2.nodes.keys())
        if not int1 or not int2:
            return child

        if rng.random() < 0.5:
            nid1 = self._pick_node_weighted(rng, p1, int1)
            nid2 = self._pick_node_weighted(rng, p2, int2)
            sub2 = _extract_subtree(p2.nodes, nid2)
            _delete_subtree(child.nodes, nid1)
            _insert_subtree(child.nodes, nid1, sub2, self.depth_cap)
        else:
            nid1 = self._pick_node_weighted(rng, p1, int1)
            nid2 = self._pick_node_weighted(rng, p2, int2)
            sn1 = child.nodes[nid1]
            sn2 = p2.nodes[nid2]
            if rng.random() < 0.5:
                child.nodes[nid1] = sn2.clone_fresh_structure()
            else:
                combined = []
                seen_u = set()
                pool = list(sn1.preds) + list(sn2.preds)
                rng.shuffle(pool)
                for s in pool:
                    u = abs(s)
                    if u not in seen_u:
                        seen_u.add(u)
                        combined.append(int(s))
                valid_ms = [m for m in self.arities if m <= len(combined)]
                m_new = int(valid_ms[int(rng.integers(0, len(valid_ms)))])
                child.nodes[nid1] = SplitNode(
                    combined[:m_new], sn1.default_child, n_classes=C
                )

        if not child.nodes:
            child.nodes[0] = p1.nodes[0].clone_fresh_structure()
        child.leaf_counts = {
            nid: np.zeros(C, dtype=np.float64) for nid in child.all_node_ids()
        }
        return child

    def _mutate(self, rng, parent, pool_sids, cohort_k):
        C = self.n_classes
        child = parent.clone_fresh(self._alloc_uid(), cohort_k)
        internals = sorted(child.nodes.keys())
        leaves = [
            nid for nid in child.leaf_ids() if (nid + 1).bit_length() <= self.depth_cap
        ]
        prunable = [nid for nid in internals if nid > 0]

        ops = [0, 1, 2]
        if leaves:
            ops.append(3)
        if prunable:
            ops.append(4)
        op = int(ops[int(rng.integers(0, len(ops)))])

        if op == 0 and internals:
            nid = self._pick_node_weighted(rng, parent, internals)
            sn = child.nodes[nid]
            pos = int(rng.integers(0, len(sn.preds)))
            other_u = {abs(s) for i, s in enumerate(sn.preds) if i != pos}
            new_p = self._sample_pairs(rng, pool_sids, 1, exclude_unsigned=other_u)
            if new_p:
                pl = list(sn.preds)
                pl[pos] = new_p[0]
                child.nodes[nid] = SplitNode(pl, sn.default_child, n_classes=C)

        elif op == 1 and internals:
            nid = self._pick_node_weighted(rng, parent, internals)
            sn = child.nodes[nid]
            if rng.random() < 0.85:
                pos = int(rng.integers(0, len(sn.preds)))
                pl = list(sn.preds)
                pl[pos] = -pl[pos]
                child.nodes[nid] = SplitNode(pl, sn.default_child, n_classes=C)
            else:
                child.nodes[nid] = SplitNode(
                    sn.preds, 1 - sn.default_child, n_classes=C
                )

        elif op == 2 and internals:
            nid = self._pick_node_weighted(rng, parent, internals)
            sn = child.nodes[nid]
            m = len(sn.preds)
            if m == 1:
                add = self._sample_pairs(
                    rng, pool_sids, 2, exclude_unsigned={abs(s) for s in sn.preds}
                )
                if len(add) == 2:
                    child.nodes[nid] = SplitNode(
                        list(sn.preds) + list(add), sn.default_child, n_classes=C
                    )
            elif m == max(self.arities) and m >= 5:
                keep_idx = sorted(rng.choice(m, size=m-2, replace=False).tolist())
                child.nodes[nid] = SplitNode(
                    [sn.preds[i] for i in keep_idx], sn.default_child, n_classes=C
                )
            else:
                if rng.random() < 0.5:
                    add = self._sample_pairs(
                        rng, pool_sids, 2, exclude_unsigned={abs(s) for s in sn.preds}
                    )
                    if len(add) == 2:
                        child.nodes[nid] = SplitNode(
                            list(sn.preds) + list(add), sn.default_child, n_classes=C
                        )
                else:
                    keep = int(rng.integers(0, 3)) if m == 3 else None
                    child.nodes[nid] = SplitNode(
                        [sn.preds[keep]] if m == 3 else list(sn.preds[:-2]), sn.default_child, n_classes=C
                    )

        elif op == 3 and leaves:
            nid = self._pick_node_weighted(rng, parent, leaves)
            m_new = int(rng.choice(self.arities))
            preds = self._sample_pairs(rng, pool_sids, m_new)
            if len(preds) == m_new:
                child.nodes[nid] = SplitNode(
                    preds, int(rng.integers(0, 2)), n_classes=C
                )

        elif op == 4 and prunable:
            nid = self._pick_node_weighted(rng, parent, prunable)
            _delete_subtree(child.nodes, nid)
        if op == 2 and internals and len(child.nodes[nid].preds) not in self.arities:
            child.nodes[nid] = sn

        child.leaf_counts = {
            nid: np.zeros(C, dtype=np.float64) for nid in child.all_node_ids()
        }
        return child

    @staticmethod
    def _stratified_subsample(y, target_n, rng, C=2):
        n = len(y)
        if n <= target_n:
            return np.arange(n, dtype=np.int32)
        if C == 2:
            idx0 = np.flatnonzero(y == 0)
            idx1 = np.flatnonzero(y == 1)
            n0_t = (
                max(1, int(round(target_n * len(idx0) / float(n))))
                if len(idx0) > 0
                else 0
            )
            n0_t = min(n0_t, len(idx0), target_n - (1 if len(idx1) > 0 else 0))
            n1_t = min(len(idx1), target_n - n0_t)
            s0 = (
                rng.choice(idx0, size=n0_t, replace=False)
                if n0_t > 0
                else np.empty(0, dtype=np.int32)
            )
            s1 = (
                rng.choice(idx1, size=n1_t, replace=False)
                if n1_t > 0
                else np.empty(0, dtype=np.int32)
            )
            out = np.concatenate((s0, s1)).astype(np.int32)
            out.sort()
            return out

        # Native C > 2 proportional stratified subsampling preserving >= 1 per present class
        cls_idx = [np.flatnonzero(y == c) for c in range(C)]
        avail = np.array([len(a) for a in cls_idx], dtype=np.int64)
        raw = target_n * (avail / float(n))
        cnt = np.floor(raw).astype(np.int64)
        for c in range(C):
            if avail[c] > 0 and cnt[c] == 0:
                cnt[c] = 1
        while cnt.sum() > target_n:
            # Trim largest over-allocated class
            c_max = int(np.argmax(cnt))
            if cnt[c_max] > 1:
                cnt[c_max] -= 1
            else:
                break
        rem = target_n - int(cnt.sum())
        if rem > 0:
            order = np.argsort(-(raw - np.floor(raw)))
            for c in order:
                if rem <= 0:
                    break
                if cnt[c] < avail[c]:
                    add = min(rem, int(avail[c] - cnt[c]))
                    cnt[c] += add
                    rem -= add
        parts = [
            rng.choice(cls_idx[c], size=int(cnt[c]), replace=False)
            for c in range(C)
            if cnt[c] > 0
        ]
        out = (
            np.concatenate(parts).astype(np.int32)
            if parts
            else np.empty(0, dtype=np.int32)
        )
        out.sort()
        return out

    def _update_rank_replay_buffer(self, xp, yb, cohort_k, groups=None):
        C = self.n_classes
        groups = np.arange(len(yb)) if groups is None else np.asarray(groups)
        rng_rep = np.random.default_rng(self.seed + 31337 * cohort_k + 97 * len(yb))
        new_ranks = compress_rows_to_ranks_nb(xp)
        new_y = yb.astype(np.uint8)
        if self.replay_ranks is None:
            idx = self._stratified_subsample(
                new_y, min(self.replay_cap, len(new_y)), rng_rep, C=C
            )
            self.replay_groups = groups[idx].copy()
            self.replay_ranks = new_ranks[idx].copy()
            self.replay_y = new_y[idx].copy()
            return
        cap = self.replay_cap
        keep_old = min(
            len(self.replay_y),
            max(C, int(round(cap * float(cohort_k) / float(cohort_k + 1)))),
        )
        keep_new = cap - keep_old
        idx_old = self._stratified_subsample(self.replay_y, keep_old, rng_rep, C=C)
        idx_new = self._stratified_subsample(
            new_y, min(keep_new, len(new_y)), rng_rep, C=C
        )
        self.replay_groups = np.concatenate((self.replay_groups[idx_old], groups[idx_new]))
        self.replay_ranks = np.vstack(
            (self.replay_ranks[idx_old], new_ranks[idx_new])
        ).copy()
        self.replay_y = np.concatenate((self.replay_y[idx_old], new_y[idx_new])).copy()

    def _select_age_protected_archive(self, pop_prior, cohort_k):
        req_prosp = self.stamp_mode == "prospective_unseen"
        eligible = []
        for ind in pop_prior:
            if ind.created_cohort < cohort_k:
                w_mem, m_score, n_past = ind.stamped_memory_stats(
                    cohort_k, self.mem_decay, require_prospective=req_prosp
                )
                if w_mem > 0.0 and n_past > 0:
                    eligible.append(
                        (m_score, ind.n_internal(), -ind.exposure, ind.uid, ind)
                    )
        # In prospective_unseen mode at k=1 (before any unseen stamps exist), fall back to
        # cohort-0 CV rank ONLY to pick which q trees enter the archive, while W_mem remains 0.
        if not eligible and req_prosp and cohort_k == 1:
            for ind in pop_prior:
                if ind.created_cohort < cohort_k:
                    w_mem, m_score, n_past = ind.stamped_memory_stats(
                        cohort_k, self.mem_decay, require_prospective=False
                    )
                    if w_mem > 0.0 and n_past > 0:
                        eligible.append(
                            (m_score, ind.n_internal(), -ind.exposure, ind.uid, ind)
                        )
        eligible.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
        return [t[4] for t in eligible[: self.archive_q]]

    def update(self, x, y, cache=None):
        self._recv_uid = self._recv_fit = self._recv_obj = None
        self.last_kept_received = self.last_keep_gap = None
        active = self.keep_margin is not None and self.k > 0 and self.deployed is not None
        if active:
            self._recv_uid = self.deployed.uid
        try:
            out = self._update_core(x, y, cache)
            if active:
                self._conservative_replacement(x, y)
        finally:
            self._recv_uid = self._recv_fit = self._recv_obj = None
        return out

    def _conservative_replacement(self, x, y):
        if self._recv_fit is None:
            raise RuntimeError("received tree was not evaluated in generation 0")
        best = self.population[0]
        gap = float(self._recv_fit - best._cur_fit)               # >= 0: how much the best evolved tree improves on the received tree
        keep = bool(best.uid == self._recv_uid or gap < self.keep_margin)
        self.last_keep_gap, self.last_kept_received = gap, int(keep)
        if not keep or best.uid == self._recv_uid:
            return
        recv = next((i for i in self.population if i.uid == self._recv_uid), None)
        if recv is None:                                           # not among the survivors: accumulate the CURRENT block on its counts
            recv = self._recv_obj
            yb, _ = validate_labels(y, n_classes=self.n_classes)
            xp = np.asarray(x[:, : self.P], dtype=np.float64)
            self._accumulate_prospective_exposure(recv, xp, yb, self._get_edges(), self.k - 1)
        self.population = ([recv] + [i for i in self.population if i.uid != recv.uid])[: self.pop_size]
        self.deployed = recv

    def _update_core(self, x, y, cache=None):
        self.last_warm_filled = 0                # per-update telemetry of the warm start; set again only if this update completes a partial population
        self.last_warm_fallback = 0
        self._tether_ref = None
        if self.tether > 0 and self.k > 0 and self.deployed is not None:
            self._tether_ref = self._tests_of(self.deployed)      # tests of the received tree
        cohort_k = self.k
        self.k += 1
        self.last_step_ind_evals = 0
        self.last_step_distinct_evals = 0
        self.last_step_row_routings = 0
        self.last_step_node_evals = 0
        self.last_actual_gen = 0
        self.last_stopped_early = False

        yb, C = validate_labels(y, n_classes=self.n_classes)
        if self.n_classes is None:
            self.n_classes = C
        xp = np.asarray(x[:, : self.P], dtype=np.float64)
        n_cur_block = int(len(yb))
        edges = self._get_edges()
        rng = np.random.default_rng(self.seed + 10007 * cohort_k + 31 * n_cur_block)

        if self.leaf_decay != 1.0 and self.population:
            self._decay_counts()

        # 0. Optional prospective_unseen stamps: evaluate prior survivors ONCE on unseen (xp, yb)
        #    using their FROZEN pre-update posteriors BEFORE any block-k evolution/selection!
        prosp_fit_map = {}
        if (
            self.stamp_mode == "prospective_unseen"
            and cohort_k > 0
            and self.use_persistence
            and self.population
        ):
            for ind in self.population:
                prosp_fit_map[ind.uid] = self._compute_prospective_unseen_fit(
                    ind, xp, yb, edges
                )

        # 1. Update decayed C-class pair-memory H
        key = (self.P, C, cohort_k, n_cur_block, "full")
        if cache is not None and key in cache:
            h = cache[key]
        else:
            h = block_counts(xp, yb, edges, C)
            if cache is not None:
                cache[key] = h

        if self.H is None or not self.carry_pairs:
            self.H = h.astype(np.float64)
        else:
            self.H = self.decay * self.H + h.astype(np.float64)

        if C == 2:
            v = self.memory_w * np.diff(safe_contrast(self.H), axis=0)[0]
            if self.memory_w < 1.0:
                v += (1.0 - self.memory_w) * np.diff(safe_contrast(h), axis=0)[0]
            K_use = min(self.K_pool, len(v))
            ix = np.argpartition(-np.abs(v), K_use - 1)[:K_use]
            ids = ix[np.argsort(-np.abs(v[ix]), kind="stable")]
            pool_sids = np.where(v[ids] >= 0.0, ids + 1, -(ids + 1)).astype(np.int32)
        else:
            S_blend = self.memory_w * safe_contrast(self.H)
            if self.memory_w < 1.0:
                S_blend = S_blend + (1.0 - self.memory_w) * safe_contrast(h)
            pool_sids = nominate_multiclass_pairs(S_blend, self.K_pool)

        # 2. Construct matched-exposure evaluation block
        if self.use_replay and self.replay_ranks is not None:
            X_rep = decompress_ranks_to_float_nb(self.replay_ranks)
            y_rep = self.replay_y.astype(np.int64)
            X_eval = np.vstack((X_rep, xp))
            y_eval = np.concatenate((y_rep, yb))
        else:
            X_eval, y_eval = xp, yb

        fold_ids = make_stratified_folds_mc(
            y_eval, self.n_cv_folds, seed=self.seed + 7919 * cohort_k + len(y_eval), C=C
        )
        if self.group_folds is not None:
            fold_ids = self.group_folds

        # 3. Generation 0 population & age-protected archive
        prev_deployed_uid = self.deployed.uid if self.deployed is not None else -1
        if cohort_k == 0 or (not self.use_persistence) or len(self.population) == 0:
            pop = [
                self._init_one_individual(
                    rng, X_eval, y_eval, edges, pool_sids, cohort_k
                )
                for _ in range(self.pop_size)
            ]
            protected_k = []
        else:
            pop = self.population
            for ind in pop:
                ind._clear_transient()
            if len(pop) < self.pop_size:
                pop = self._warm_start_population(rng, X_eval, y_eval, edges, pool_sids, cohort_k)
            if self.use_archive:
                protected_k = self._select_age_protected_archive(pop, cohort_k)
            else:
                protected_k = []

        seen_sigs = set()
        for ind in pop:
            self._evaluate_matched_exposure(
                ind,
                X_eval,
                y_eval,
                fold_ids,
                edges,
                cohort_k,
                n_cur_block,
                seen_sigs=seen_sigs,
            )

        stop = Incumbent(min(i._cur_fit for i in pop), self.patience)
        self.search = stop
        self.growth = self.mutations = self.noop = 0
        # 4. Run up to G generations (with optional pre-declared plateau early stop)
        n_off = self.pop_size - self.elitism
        best_blk_hist = [min(ind._cur_fit_blk for ind in pop)]
        actual_gen = 0
        stopped_early = False

        for g_idx in range(self.n_gen):
            pop.sort(
                key=lambda ind: (ind._cur_fit, ind.n_internal(), -ind.exposure, ind.uid)
            )
            next_pop = list(pop[: self.elitism])
            sel_pool = _dedup_by_uid(pop, protected_k) if protected_k else pop
            for _ in range(n_off):
                if rng.random() < self.p_cx:
                    p1 = self._tournament_select(rng, sel_pool)
                    p2 = self._tournament_select(rng, sel_pool)
                    child = self._crossover(rng, p1, p2, cohort_k)
                else:
                    p1 = self._tournament_select(rng, sel_pool)
                    child = self._mutate(rng, p1, pool_sids, cohort_k)
                    self.mutations += 1
                    self.noop += int(child.structure_signature()==p1.structure_signature())
                    self.growth += int(child.n_internal() > p1.n_internal())
                self._evaluate_matched_exposure(
                    child,
                    X_eval,
                    y_eval,
                    fold_ids,
                    edges,
                    cohort_k,
                    n_cur_block,
                    seen_sigs=seen_sigs,
                )
                next_pop.append(child)
            pop = next_pop
            actual_gen = g_idx + 1
            cur_best_blk = min(ind._cur_fit_blk for ind in pop)
            best_blk_hist.append(cur_best_blk)

            stale = stop.step(min(i._cur_fit for i in pop))
            if stale and actual_gen >= self.min_gen:
                stopped_early = True
                break
            if self.plateau_tol is not None and actual_gen >= max(
                self.plateau_warmup, self.plateau_patience
            ):
                prev_ref = best_blk_hist[actual_gen - self.plateau_patience]
                if (prev_ref - cur_best_blk) <= self.plateau_tol:
                    stopped_early = True
                    break

        self.last_actual_gen = actual_gen
        self.last_stopped_early = stopped_early

        # 5. Final competition on valid combined evidence
        final_pool = _dedup_by_uid(pop, protected_k) if protected_k else list(pop)
        final_pool.sort(
            key=lambda ind: (ind._cur_fit, ind.n_internal(), -ind.exposure, ind.uid)
        )
        self.population = final_pool[: self.pop_size]
        if self.population[0]._cur_fit != stop.best:
            raise RuntimeError("Deployment loss disagrees with incumbent")

        prot_uids = {ind.uid for ind in protected_k}
        live_uids = {ind.uid for ind in self.population}
        self.last_archive_size = len(prot_uids)
        self.last_archive_survived_frac = (
            float(len(prot_uids & live_uids)) / float(len(prot_uids))
            if prot_uids
            else float("nan")
        )
        self.last_deployed_from_archive = (
            1.0 if (prot_uids and self.population[0].uid in prot_uids) else 0.0
        )
        self.last_pop_prior_frac = (
            float(
                np.mean(
                    [
                        1.0 if ind.created_cohort < cohort_k else 0.0
                        for ind in self.population
                    ]
                )
            )
            if self.population
            else 0.0
        )

        # 6. Accumulate exact prospective exposure & cohort-k stamp on arriving block (xp, yb)
        for ind in self.population:
            self._accumulate_prospective_exposure(
                ind, xp, yb, edges, cohort_k, prosp_fit_map=prosp_fit_map
            )

        # 7. Deploy best individual by combined criterion
        self.deployed = self.population[0]
        if cohort_k > 0 and self.deployed.uid != prev_deployed_uid:
            self.n_deployed_changes += 1

        if self.use_archive:
            next_arch = self._select_age_protected_archive(
                self.population, cohort_k + 1
            )
            self.archive_uids = [ind.uid for ind in next_arch]
        else:
            self.archive_uids = []

        self.event_log.append(
            dict(
                cohort_step=int(cohort_k),
                deployed_uid=int(self.deployed.uid),
                created_cohort=int(self.deployed.created_cohort),
                deployed_exposure=int(self.deployed.exposure),
                deployed_changed=bool(
                    cohort_k > 0 and self.deployed.uid != prev_deployed_uid
                ),
                deployed_from_archive=bool(self.last_deployed_from_archive > 0.5),
                fit_blk=float(self.deployed._cur_fit_blk),
                fit_comb=float(self.deployed._cur_fit),
                mem_weight_frac=float(self.deployed._cur_w_mem_frac),
                n_stamped_blocks=int(len(self.deployed.fitness_history)),
                err_bal_cv=float(self.deployed._cur_err),
                cons_aligned=float(self.deployed._cur_cons),
                ind_evals=int(self.last_step_ind_evals),
                distinct_evals=int(self.last_step_distinct_evals),
                actual_gen=int(actual_gen),
                stopped_early=bool(stopped_early),
                row_routings=int(self.last_step_row_routings),
            )
        )

        # 8. Update bounded rank-compressed replay reservoir
        if self.use_replay:
            self._update_rank_replay_buffer(xp, yb, cohort_k, self.groups)

    def verify_invariants(self):
        n_edges = len(self._get_edges())
        assert self.deployed is not None
        assert len(self.population) == self.pop_size
        self.deployed.verify_invariants(self.depth_cap, n_edges)
        for ind in self.population:
            ind.verify_invariants(self.depth_cap, n_edges)
        if not self.use_replay:
            assert self.replay_ranks is None and self.replay_y is None
        else:
            assert (
                self.replay_ranks is not None and len(self.replay_y) <= self.replay_cap
            )
            assert self.replay_ranks.dtype == np.uint16

    def predict(self, x):
        C = self.n_classes
        xp = np.asarray(x[:, : self.P], dtype=np.float64)
        edges = self._get_edges()
        ind = self.deployed
        (
            nids,
            _,
            n_nodes,
            is_int,
            arity,
            preds_mat,
            dchild,
            left_ch,
            right_ch,
            _,
        ) = ind.flatten()
        p_map, pi_tr = ind.compute_posteriors(self.backoff_m)
        p_node = np.array([p_map[nid] for nid in nids], dtype=np.float64)

        gene_sets = {0: set()}
        for nid in nids:
            if nid in ind.nodes:
                gs = gene_sets[nid] | distinct_genes_in_preds(
                    ind.nodes[nid].preds, edges
                )
                gene_sets[2 * nid + 1] = gs
                gene_sets[2 * nid + 2] = gs
        node_path_genes = np.array(
            [len(gene_sets[nid]) for nid in nids], dtype=np.int32
        )

        (
            proba,
            y_hat,
            path_genes,
            path_tests,
            path_nodes,
            patient_hit_mt,
            patient_split_vote,
            patient_min_margin,
            patient_mean_margin,
            tot_ne,
            tot_pe,
            tot_pt,
            tot_pu,
            tot_ru,
        ) = eval_tree_predict_mc_nb(
            xp,
            edges,
            n_nodes,
            is_int,
            arity,
            preds_mat,
            dchild,
            left_ch,
            right_ch,
            p_node,
            pi_tr,
            node_path_genes,
            C,
        )
        n = len(xp)
        pg = float(path_genes.mean()) if n else 0.0
        if C == 2:
            p_cal = proba[:, 1].copy()
            pi_scalar = float(pi_tr[1])
        else:
            p_cal = proba.max(axis=1)
            pi_scalar = pi_tr.copy()
        assert proba.shape == (n, C), f"proba shape {proba.shape} != {(n, C)}"
        assert (
            y_hat.dtype == np.int64
        ), "y_hat must be integer class indices (never silent bool)"

        return dict(
            proba=proba,
            p_cal=p_cal,
            y_hat=y_hat,
            pi_train=pi_scalar,
            pi_train_vec=pi_tr.copy(),
            n_classes=C,
            path_genes=pg,
            infer_inputs=pg,
            path_tests=float(path_tests.mean()) if n else 0.0,
            path_nodes=float(path_nodes.mean()) if n else 0.0,
            frac_patients_multitest=float(patient_hit_mt.mean()) if n else 0.0,
            mean_vote_margin=float(patient_mean_margin.mean()) if n else 1.0,
            min_vote_margin=float(patient_min_margin.mean()) if n else 1.0,
            frac_split_vote=float(patient_split_vote.mean()) if n else 0.0,
            patient_vote_margin=patient_min_margin,
            patient_hit_mt=patient_hit_mt,
            patient_split_vote=patient_split_vote,
            node_evals=int(tot_ne),
            pred_evals=int(tot_pe),
            pred_ties=int(tot_pt),
            pred_unavail=int(tot_pu),
            node_undecided=int(tot_ru),
        )

    def active_tree_dict(self):
        if self.deployed is None:
            return {}
        return {int(nid): tuple(sn.preds) for nid, sn in self.deployed.nodes.items()}

    def active_relations(self):
        if self.deployed is None:
            return set()
        return set(itertools.chain(*(sn.preds for sn in self.deployed.nodes.values())))

    def panel_genes(self):
        rel = self.active_relations()
        if not rel:
            return 0
        e = self._get_edges()
        a = np.abs(np.array(sorted(rel), dtype=np.int32)) - 1
        return int(len(np.unique(e[a])))

    def tree_stats(self):
        e = self._get_edges()
        ind = self.deployed
        internals = [sn.preds for sn in ind.nodes.values()] if ind is not None else []
        ar_cnt = {1: 0, 3: 0, 5: 0}
        n_disj_mt = 0
        n_ovlp_mt = 0
        ng_list = []
        tot_t = 0
        tot_ng = 0
        cons_vals = []
        for sn in ind.nodes.values() if ind is not None else []:
            s = sn.preds
            m = len(s)
            if m in ar_cnt:
                ar_cnt[m] += 1
            gs = distinct_genes_in_preds(s, e)
            ng_list.append(len(gs))
            tot_t += m
            tot_ng += len(gs)
            if m >= 3:
                if len(gs) == 2 * m:
                    n_disj_mt += 1
                else:
                    n_ovlp_mt += 1
                st = sn.khist_stats()
                if math.isfinite(st["cons"]):
                    cons_vals.append(st["cons"])
        real_depth = ind.max_depth() if ind is not None else 0
        n_int = len(internals)
        return dict(
            n_nodes=2 * n_int + 1,
            n_internal=n_int,
            n_leaves=n_int + 1,
            real_depth=real_depth,
            depth_cap_hit=int(real_depth >= self.depth_cap),
            is_zero_split=int(n_int == 0),
            is_stump=int(n_int <= 1),
            arity_cnt_1=ar_cnt[1],
            arity_cnt_3=ar_cnt[3],
            arity_cnt_5=ar_cnt[5],
            n_multitest_nodes=n_disj_mt + n_ovlp_mt,
            model_has_multitest=int((n_disj_mt + n_ovlp_mt) > 0),
            n_disjoint_mt_nodes=n_disj_mt,
            n_overlap_mt_nodes=n_ovlp_mt,
            genes_per_node=float(np.mean(ng_list)) if ng_list else 0.0,
            genes_per_test=float(tot_ng) / float(tot_t) if tot_t > 0 else 0.0,
            max_arity_used=max((len(s) for s in internals), default=0),
            mean_arity_used=float(np.mean([len(s) for s in internals]))
            if internals
            else 0.0,
            panel_genes=self.panel_genes(),
            deployed_exposure=int(ind.exposure) if ind is not None else 0,
            deployed_age_cohorts=int(max(0, (self.k - 1) - ind.created_cohort))
            if ind is not None
            else 0,
            deployed_mem_weight=float(ind._cur_w_mem_frac) if ind is not None else 0.0,
            deployed_n_stamped_blocks=int(len(ind.fitness_history))
            if ind is not None
            else 0,
            deployed_from_archive=float(self.last_deployed_from_archive),
            archive_survived_frac=float(self.last_archive_survived_frac),
            pop_prior_frac=float(self.last_pop_prior_frac),
            mean_node_cons=float(np.mean(cons_vals)) if cons_vals else float("nan"),
            pop_size_live=len(self.population),
            pop_mean_age=float(
                np.mean(
                    [max(0, (self.k - 1) - x.created_cohort) for x in self.population]
                )
            )
            if self.population
            else 0.0,
        )

    def byte_breakdown(self):
        bytes_pair = int(self.H.nbytes) if self.H is not None else 0
        bytes_replay = 0
        ret_rows = 0
        if self.replay_ranks is not None:
            bytes_replay = int(self.replay_ranks.nbytes + self.replay_y.nbytes)
            ret_rows = int(len(self.replay_y))

        def _ind_bytes(ind):
            b_leaf = sum(int(arr.nbytes) + 16 for arr in ind.leaf_counts.values())
            b_nodes = sum(sn.nbytes_stats() for sn in ind.nodes.values())
            b_hist = len(ind.fitness_history) * 64
            return b_leaf + b_nodes + b_hist + 64, b_hist

        bytes_tree = _ind_bytes(self.deployed)[0] if self.deployed is not None else 0
        bytes_pop = 0
        bytes_stamped = 0
        for ind in self.population:
            bt, bh = _ind_bytes(ind)
            bytes_pop += bt
            bytes_stamped += bh
        bytes_archive_meta = len(self.archive_uids) * 8

        saved_e = self._edges_cache
        self._edges_cache = None
        try:
            bytes_pickle = len(pickle.dumps(self, protocol=5))
        finally:
            self._edges_cache = saved_e

        return dict(
            bytes_tree=int(bytes_tree),
            bytes_population=int(bytes_pop + bytes_archive_meta),
            bytes_stamped_memory=int(bytes_stamped + bytes_archive_meta),
            bytes_banks=int(bytes_pop + bytes_archive_meta),
            bytes_pair_memory=int(bytes_pair),
            bytes_replay=int(bytes_replay),
            bytes_total_formula=int(
                bytes_pop + bytes_archive_meta + bytes_pair + bytes_replay
            ),
            bytes_pickle=int(bytes_pickle),
            n_active_nodes=2 * self.deployed.n_internal() + 1
            if self.deployed is not None
            else 1,
            n_internal_nodes=self.deployed.n_internal()
            if self.deployed is not None
            else 0,
            n_candidates_monitored=len(self.population),
            retained_rows=int(ret_rows),
        )

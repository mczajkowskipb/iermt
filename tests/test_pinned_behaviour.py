"""Tests that pin behaviour previously covered only by identity checks: continuity metrics on two different trees (hand-computed), the routing of tied
rows, the exact decay of stored counts, the state-format and consistency checks of the import, the replacement branch of the KEEP control, parameter
validation, per-update telemetry, and the tether penalty not being stored in fitness stamps. Synthetic data only."""
import copy
import json

import numpy as np
import pytest

from iermt import IERMTStream
from iermt import continuity as cont
from iermt import transfer as tr
from iermt.learner import Individual, SplitNode

KW = dict(alpha_size=0.02, population=12, max_generations=6, min_generations=1, patience=None, random_state=4331)


def data(n=200, p=14, seed=4330):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    y = (x[:, 0] + 0.3 * rng.normal(size=n) > x[:, 1]).astype(int)
    return x, y, np.arange(n)


def fitted(mode="pop_only", options=None, blocks=1, **kw):
    est = IERMTStream(mode, **{**KW, **kw}, learner_options=options)
    x, y, g = data()
    for idx in np.array_split(np.arange(len(y)), blocks):
        est.partial_fit(x[idx], y[idx], g[idx])
    return est


def eid(L, a, b, sign=1):
    """Signed edge id of the relation 'panel position a > panel position b' (sign=-1: reversed)."""
    e = L._get_edges()
    return sign * (int(np.flatnonzero((e[:, 0] == a) & (e[:, 1] == b))[0]) + 1)


def with_tree(est, spec):
    """Estimator whose deployed tree is the hand-made tree spec = {node id: (signed edge ids, default child)}."""
    est = copy.deepcopy(est)
    L = est.learner_
    nodes = {nid: SplitNode(list(p), d, L.n_classes) for nid, (p, d) in spec.items()}
    L.deployed = Individual(10_000 + len(spec), 0, nodes, n_classes=L.n_classes)
    L.population = [L.deployed]
    return est


def panel_matrix(est, rows):
    """Raw input matrix whose panel columns hold ``rows`` (panel positions 0..len(row)-1), other columns 0."""
    x = np.zeros((len(rows), est.n_features_in_))
    for i, r in enumerate(rows):
        x[i, est.columns_[: len(r)]] = r
    return x


@pytest.fixture(scope="module")
def base():
    return fitted()


# ------------------------------------------------------------------ continuity metrics on different trees
def test_continuity_of_two_different_trees_is_hand_computable(base):
    L = base.learner_
    s01, s23, s45, s67 = (eid(L, a, b) for a, b in ((0, 1), (2, 3), (4, 5), (6, 7)))
    before = with_tree(base, {0: ([s01], 0), 1: ([s23], 0)})
    after = with_tree(base, {0: ([s01], 0), 1: ([s67], 0), 2: ([s45], 0)})
    c = cont.continuity(before, after)
    assert cont.tests_of(before) and len(cont.tests_of(before)) == 2 and len(cont.tests_of(after)) == 3
    assert c["preserved_test_frac"] == pytest.approx(1 / 2)            # shared tests / tests BEFORE (not after)
    assert c["test_jaccard"] == pytest.approx(1 / 4) and c["pair_jaccard"] == pytest.approx(1 / 4)
    assert c["gene_jaccard"] == pytest.approx(2 / 8)                   # genes {0,1,2,3} and {0,1,4,5,6,7}
    assert c["root_same"] == 1.0
    assert (c["n_tests_before"], c["n_tests_after"], c["n_genes_before"], c["n_genes_after"]) == (2, 3, 4, 6)


def test_reversed_root_test_is_a_different_test_but_the_same_pair(base):
    L = base.learner_
    s01, s23 = eid(L, 0, 1), eid(L, 2, 3)
    before = with_tree(base, {0: ([s01], 0), 1: ([s23], 0)})
    after = with_tree(base, {0: ([-s01], 0), 1: ([s23], 0)})
    c = cont.continuity(before, after)
    assert c["root_same"] == 0.0                                       # signed: the reversed relation is another test
    assert c["pair_jaccard"] == 1.0 and c["gene_jaccard"] == 1.0
    assert c["test_jaccard"] == pytest.approx(1 / 3) and c["preserved_test_frac"] == pytest.approx(1 / 2)


def test_tied_rows_follow_the_default_child_in_paths_and_agree_with_decision_path(base):
    L = base.learner_
    s01, s23 = eid(L, 0, 1), eid(L, 2, 3)
    left = with_tree(base, {0: ([s01], 0), 1: ([s23], 0)})
    right = with_tree(base, {0: ([s01], 1), 1: ([s23], 0)})
    # rows: x0 > x1 (right), x0 < x1 (left), x0 == x1 (tie), x0 < x1 with x2 > x3
    X = panel_matrix(left, [[2, 1, 0, 0], [1, 2, 0, 0], [1, 1, 0, 0], [1, 2, 3, 1]])
    for est, tie_branch in ((left, 0), (right, 1)):
        paths = cont.paths(est, X)
        assert [p[0][1] for p in paths] == [1, 0, tie_branch, 0]
        ids = est.decision_path(X)                                      # same routing, expressed as heap node ids
        for p, path in zip(paths, ids):
            assert [b for _, b in p] == [int(c == 2 * parent + 2) for parent, c in zip(path[:-1], path[1:])]
    c = cont.continuity(left, right, X)
    assert c["path_agreement"] == pytest.approx(3 / 4) and c["path_step_jaccard"] == pytest.approx(3 / 4)
    assert c["test_jaccard"] == 1.0 and c["root_same"] == 1.0


# ------------------------------------------------------------------ decay of stored counts
def test_decay_counts_scales_every_stored_aggregate_exactly():
    est = fitted("persistent", dict(leaf_decay=0.5))
    L = est.learner_
    snap = {}
    for ind in L.population:
        snap[ind.uid] = (ind.exposure, {k: v.copy() for k, v in ind.leaf_counts.items()},
                         {k: (sn.k_hist.copy(), sn.ab_routes.copy(), sn.ab_ag_num, sn.ab_ag_den, sn.ab_m_sum, sn.ab_n, sn.node_exposure) for k, sn in ind.nodes.items()})
    assert any(v.sum() > 0 for s in snap.values() for v in s[1].values())
    L._decay_counts()
    for ind in L.population:
        exposure, leaf, nodes = snap[ind.uid]
        assert ind.exposure == pytest.approx(0.5 * exposure)
        for k, v in leaf.items():
            assert np.allclose(ind.leaf_counts[k], 0.5 * v) and ind.leaf_counts[k].sum() == pytest.approx(0.5 * v.sum())
        for k, (kh, routes, an, ad, ms, n, ne) in nodes.items():
            sn = ind.nodes[k]
            assert np.allclose(sn.k_hist, 0.5 * kh) and np.allclose(sn.ab_routes, 0.5 * routes)
            assert (sn.ab_ag_num, sn.ab_ag_den, sn.ab_m_sum, sn.ab_n, sn.node_exposure) == pytest.approx((0.5 * an, 0.5 * ad, 0.5 * ms, 0.5 * n, 0.5 * ne))


def test_update_applies_the_decay_before_the_new_block_is_counted():
    x, y, g = data(240)
    first, second = np.arange(120), np.arange(120, 240)
    totals = {}
    for decay in (1.0, 0.0):
        est = IERMTStream("persistent", **KW, learner_options=dict(leaf_decay=decay))
        est.partial_fit(x[first], y[first], g[first])
        est.partial_fit(x[second], y[second], g[second])
        totals[decay] = [ind.leaf_counts[0].sum() for ind in est.learner_.population]
    assert all(t == pytest.approx(120) for t in totals[0.0])                  # nothing of the first block is kept
    assert any(t > 120 + 1e-9 for t in totals[1.0])                           # without decay the survivors keep the first block as well


# ------------------------------------------------------------------ import checks
def test_import_refuses_a_foreign_format_inconsistent_state_and_unfitted_estimators():
    est = fitted()
    meta, arrays = tr.export_state(est, "tree")
    assert tr.import_state(meta, arrays, IERMTStream("pop_only", **KW)).learner_.deployed is not None
    with pytest.raises(ValueError, match="unknown state format"):
        tr.import_state({**meta, "format": "something-else-1"}, arrays, IERMTStream("pop_only", **KW))
    with pytest.raises(ValueError, match="unknown state format"):
        tr.import_state({k: v for k, v in meta.items() if k != "format"}, arrays, IERMTStream("pop_only", **KW))
    bad = json.loads(json.dumps(meta))
    bad["learner"]["deployed_uid"] = 10 ** 9
    with pytest.raises(ValueError, match="deployed tree is not among"):
        tr.import_state(bad, arrays, IERMTStream("pop_only", **KW))
    bad = json.loads(json.dumps(meta))
    bad["learner"]["n_classes"] = 5
    with pytest.raises(ValueError, match="inconsistent state"):
        tr.import_state(bad, arrays, IERMTStream("pop_only", **KW))
    with pytest.raises(ValueError, match="not fitted"):
        tr.export_state(IERMTStream("pop_only", **KW), "tree")
    with pytest.raises(ValueError, match="not fitted"):
        tr.state_bytes(IERMTStream("pop_only", **KW), "full")
    with pytest.raises(ValueError, match="level must be one of"):
        tr.export_state(est, "everything")


# ------------------------------------------------------------------ KEEP: replacement branch
def keep_setup():
    est = fitted("pop_only", dict(keep_margin=1e9), blocks=2)
    L = est.learner_
    x, y, _ = data(80, seed=9)
    z, yb = est._transform(x), est.encoder_.transform(y)
    return est, L, z, yb


def test_keep_replacement_when_the_received_tree_is_no_longer_in_the_population():
    est, L, z, yb = keep_setup()
    recv = copy.deepcopy(L.population[-1])
    recv.uid = 999_999
    before, stamps = recv.leaf_counts[0].sum(), len(recv.fitness_history)
    L._recv_uid, L._recv_fit, L._recv_obj = recv.uid, L.population[0]._cur_fit, recv        # gap 0 < margin: keep the received tree
    size = len(L.population)
    L._conservative_replacement(z, yb)
    assert L.deployed is recv and L.population[0] is recv and len(L.population) == size
    assert L.last_kept_received == 1 and L.last_keep_gap == pytest.approx(0.0)
    assert recv.leaf_counts[0].sum() == pytest.approx(before + len(yb))                      # the current block was counted on the received tree
    assert len(recv.fitness_history) == stamps + 1 and recv.fitness_history[-1]["cohort"] == L.k - 1


def test_keep_replacement_when_the_received_tree_survived_but_is_not_the_best():
    est, L, z, yb = keep_setup()
    recv = L.population[-1]
    L._recv_uid, L._recv_fit, L._recv_obj = recv.uid, L.population[0]._cur_fit + 0.001, copy.deepcopy(recv)
    n_before = recv.leaf_counts[0].sum()
    L._conservative_replacement(z, yb)
    assert L.deployed is recv and L.population[0] is recv and len({i.uid for i in L.population}) == len(L.population)
    assert recv.leaf_counts[0].sum() == pytest.approx(n_before)                              # a survivor already has the block counted
    assert L.last_kept_received == 1 and L.last_keep_gap == pytest.approx(0.001)


def test_keep_does_nothing_when_the_evolved_tree_wins_by_the_margin():
    est, L, z, yb = keep_setup()
    L.keep_margin = 0.01
    best = L.population[0]
    L._recv_uid, L._recv_fit, L._recv_obj = L.population[-1].uid, best._cur_fit + 0.05, copy.deepcopy(L.population[-1])
    L._conservative_replacement(z, yb)
    assert L.deployed is best and L.last_kept_received == 0 and L.last_keep_gap == pytest.approx(0.05)


# ------------------------------------------------------------------ validation, telemetry, stamps
@pytest.mark.parametrize("options,message", [(dict(leaf_decay=1.5), "leaf_decay must be in"), (dict(leaf_decay=-0.1), "leaf_decay must be in"),
                                             (dict(tether=-1.0), "tether must be >= 0"), (dict(keep_margin=-0.5), "keep_margin must be None or >= 0"),
                                             (dict(mem_decay=0.0), "mem_decay must be in"), (dict(stamp_mode="nope"), "Unknown stamp_mode"),
                                             (dict(archive_q=0), "archive_q must be in"), (dict(node_bias="x"), "node_bias must be")])
def test_learner_parameters_are_validated_with_value_errors(options, message):
    from iermt.learner import IERMTLearner
    with pytest.raises(ValueError, match=message):
        IERMTLearner(mode="persistent_memory", P=8, n_classes=2, pop_size=10, **options)


def test_unknown_mode_is_a_value_error():
    from iermt.learner import IERMTLearner
    with pytest.raises(ValueError, match="Unknown mode"):
        IERMTLearner(mode="nonsense", P=8, n_classes=2)


def test_warm_start_telemetry_is_reset_at_every_update():
    est = fitted("pop_only")
    factory = lambda: IERMTStream("pop_only", **KW)  # noqa: E731
    est, _ = tr.boundary(est, "tree", factory)
    x, y, g = data(120, seed=5)
    est.partial_fit(x, y, g)
    assert est.learner_.last_warm_filled + est.learner_.last_warm_fallback == est.learner_.pop_size - 1
    est.partial_fit(*data(120, seed=6))                                           # the population is full: no warm start in this update
    assert (est.learner_.last_warm_filled, est.learner_.last_warm_fallback) == (0, 0)


def test_tether_penalty_steers_the_search_but_is_not_stored_in_the_fitness_stamps():
    est = fitted("persistent", dict(tether=5.0), blocks=2)
    L = est.learner_
    assert any(ind._cur_pen > 0 for ind in L.population)
    checked = 0
    for ind in L.population:
        h = ind.fitness_history[-1] if ind.fitness_history else None
        if h is not None and h["cohort"] == L.k - 1:
            assert h["fit_blk"] == pytest.approx(ind._cur_fit_blk - ind._cur_pen) and h["fit_comb"] == pytest.approx(ind._cur_fit - ind._cur_pen)
            checked += 1
    assert checked > 0

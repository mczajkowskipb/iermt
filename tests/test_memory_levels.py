"""Transfer states: strip levels, options, warm start, export/import, leakage (poison) tests. Synthetic data only."""
import json

import numpy as np
import pytest

from iermt import IERMTStream
from iermt import continuity as cont
from iermt import transfer as tr
from iermt.relations import block_counts

KW = dict(alpha_size=0.02, population=12, max_generations=6, min_generations=1, patience=None, random_state=4331)


def data(n=240, p=14, seed=4330):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    y = (x[:, 0] + 0.3 * rng.normal(size=n) > x[:, 1]).astype(int)
    g = np.arange(n)
    return x, y, g


def blocks(x, y, g, k=3):
    return [(x[i], y[i], g[i]) for i in np.array_split(np.arange(len(y)), k)]


def make(mode, **kw):
    return lambda: IERMTStream(mode, **{**KW, **kw})


def run_blocks(est, bl, level=None, factory=None, n=None):
    for i, (x, y, g) in enumerate(bl[:n]):
        est.partial_fit(x, y, g)
        if level is not None and i < len(bl[:n]) - 1:
            est, _ = tr.boundary(est, level, factory)
    return est


# ------------------------------------------------------------------ strip levels
def trained(mode="persistent_replay", **kw):
    x, y, g = data()
    est = IERMTStream(mode, **{**KW, **kw})
    run_blocks(est, blocks(x, y, g))
    return est


def test_strip_levels():
    for level in tr.LEVELS:
        est = trained()
        L = est.learner_
        assert L.H is not None and L.replay_ranks is not None and L.archive_uids and L.deployed.fitness_history
        tr.strip_state(est, level)
        assert L.event_log == []
        if level == "none":
            assert L.population == [] and L.deployed is None and L.H is None and L.k == 0
        if level in ("tree", "tree_struct"):
            assert len(L.population) == 1 and L.population[0] is L.deployed
        if level in ("none", "tree", "tree_struct", "population"):
            assert L.H is None and L.archive_uids == [] and all(i.fitness_history == [] for i in L.population)
        if level != "full":
            assert L.replay_ranks is None and L.replay_y is None and L.replay_groups is None
        if level == "tree_struct":
            d = L.deployed
            assert d.exposure == 0 and all(not a.any() for a in d.leaf_counts.values())
            assert all(not s.k_hist.any() and not s.ab_routes.any() and s.node_exposure == 0 for s in d.nodes.values())
        if level == "tree":
            assert L.deployed.leaf_counts[0].sum() > 0
        if level == "population":
            assert len(L.population) == KW["population"] and L.deployed.leaf_counts[0].sum() > 0
        if level == "population_pairs":
            assert L.H is not None and L.replay_ranks is None and L.archive_uids and L.deployed.fitness_history
        if level == "full":
            assert L.H is not None and L.replay_ranks is not None and len(L.replay_y) > 0
        # transient evaluation caches are gone at every level
        assert all(i._cur_node_err is None and i._cur_nid_list is None for i in L.population)


def test_state_bytes_monotone_and_measured():
    sizes = [tr.state_bytes(trained(), lv) for lv in tr.LEVELS]
    assert abs(sizes[2] - sizes[1]) < 100                      # tree_struct differs from tree only by the zeroed counts
    assert sizes[0] < sizes[1] < sizes[3] < sizes[4] <= sizes[5]
    d = tr.state_bytes(trained(), "full", detail=True)
    assert d["total"] == d["json_total"] + d["npz_total"] and d["H_raw"] > 0 and d["replay_raw"] > 0


# ------------------------------------------------------------------ flags
def test_scratch_pair_table_is_last_block_only():
    x, y, g = data()
    bl = blocks(x, y, g)
    est = IERMTStream("cold", **KW, learner_options=dict(carry_pairs=False))
    est.partial_fit(*bl[0])
    est.partial_fit(*bl[1])
    L = est.learner_
    z = est._transform(bl[1][0])
    assert np.array_equal(L.H, block_counts(z, bl[1][1].astype(int), L._get_edges(), 2).astype(float))
    ref = IERMTStream("cold", **KW)
    ref.partial_fit(*bl[0])
    ref.partial_fit(*bl[1])
    assert not np.array_equal(ref.learner_.H, L.H)          # the 'Restart' mode keeps the decayed history


def test_scratch_with_strip_none_has_no_source_information():
    x, y, g = data()
    bl = blocks(x, y, g)
    factory = make("cold", learner_options=dict(carry_pairs=False))
    est = factory()
    est.partial_fit(*bl[0])
    fm = (est.columns_, est.medians_)
    est, _ = tr.boundary(est, "none", factory)
    assert est.learner_.H is None and est.learner_.population == [] and est.learner_.k == 0
    est.partial_fit(*bl[1])
    fresh = factory()
    fresh.fit(bl[1][0], bl[1][1], bl[1][2], feature_map=fm)
    assert est.learner_.deployed.structure_signature() == fresh.learner_.deployed.structure_signature()


def test_use_stamps_use_archive_decoupled():
    x, y, g = data()
    bl = blocks(x, y, g)
    base = IERMTStream("persistent", **KW)                       # 'Persist' = stamps + archive
    a = IERMTStream("persistent", **KW, learner_options=dict(use_archive=False))
    s = IERMTStream("persistent", **KW, learner_options=dict(use_stamps=False))
    for est in (base, a, s):
        for b in bl:
            est.partial_fit(*b)
    assert base.learner_.archive_uids and a.learner_.archive_uids == [] and s.learner_.archive_uids
    assert base.learner_.use_stamps and a.learner_.use_stamps and not s.learner_.use_stamps
    assert not a.learner_.use_archive and s.learner_.use_archive
    assert any(i._cur_w_mem_frac > 0 for i in base.learner_.population)
    assert all(i._cur_w_mem_frac == 0 for i in s.learner_.population)
    # 'pop_only' = persistent population without stamps/archive
    p = IERMTStream("pop_only", **KW)
    for b in bl:
        p.partial_fit(*b)
    assert p.learner_.archive_uids == [] and not p.learner_.use_stamps


def test_leaf_decay():
    x, y, g = data()
    bl = blocks(x, y, g)
    full = IERMTStream("persistent", **KW)
    half = IERMTStream("persistent", **KW, learner_options=dict(leaf_decay=0.5))
    for est in (full, half):
        est.partial_fit(*bl[0])
    assert np.array_equal(full.learner_.deployed.leaf_counts[0], half.learner_.deployed.leaf_counts[0])
    uid = half.learner_.deployed.uid
    before = {i.uid: i.leaf_counts[0].copy() for i in half.learner_.population}
    half._update(half._transform(bl[1][0]), half.encoder_.transform(bl[1][1]), None)
    for i in half.learner_.population:
        if i.uid in before:   # survivor: decayed stored counts + new block
            assert np.all(i.leaf_counts[0] >= 0.5 * before[i.uid] - 1e-9)
    assert half.learner_.deployed.leaf_counts[0].sum() <= len(bl[1][1]) + 0.5 * len(bl[0][1]) + 1e-9
    assert uid >= 1


# ------------------------------------------------------------------ warm start
def test_warm_start_fills_population_and_keeps_received_tree():
    x, y, g = data()
    bl = blocks(x, y, g)
    factory = make("pop_only")
    est = factory()
    est.partial_fit(*bl[0])
    est, _ = tr.boundary(est, "tree", factory)
    L = est.learner_
    received = L.deployed
    sig, uid = received.structure_signature(), received.uid
    assert len(L.population) == 1
    z = est._transform(bl[1][0])
    yy = est.encoder_.transform(bl[1][1])
    pool = np.arange(1, 40, dtype=np.int32)
    pop = L._warm_start_population(np.random.default_rng(1), z, yy, L._get_edges(), pool, 1)
    assert len(pop) == L.pop_size and pop[0] is received and pop[0].uid == uid
    assert len({i.structure_signature() for i in pop}) == L.pop_size
    assert sum(i.structure_signature() == sig for i in pop) == 1
    est.partial_fit(*bl[1])
    assert len(est.learner_.population) == est.learner_.pop_size
    assert est.learner_.last_warm_filled + est.learner_.last_warm_fallback == est.learner_.pop_size - 1
    # full evolution is run: generation floor reached, nothing frozen
    assert est.learner_.last_actual_gen >= 1


def test_default_modes_never_trigger_warm_start():
    est = trained("persistent_replay")
    assert est.learner_.last_warm_filled == 0 and est.learner_.last_warm_fallback == 0


# ------------------------------------------------------------------ export / import
@pytest.mark.parametrize("level", ["tree", "tree_struct", "population", "population_pairs", "full"])
def test_roundtrip_predicts_identically(level, tmp_path):
    est = trained()
    factory = make("persistent_replay")
    meta, arrays = tr.export_state(est, level)
    tr.write_state(meta, arrays, tmp_path / "s")
    m2, a2 = tr.read_state(tmp_path / "s")
    assert json.loads(json.dumps(m2)) == m2 and all(a.dtype != object for a in a2.values())
    new = tr.import_state(m2, a2, factory())
    x = data()[0]
    if level != "tree_struct":     # structure-only state has no counts, hence different posteriors
        assert np.array_equal(est.predict_proba(x), new.predict_proba(x))
    assert new.learner_.deployed.structure_signature() == est.learner_.deployed.structure_signature()
    assert tr.state_bytes(new, level) == tr.state_bytes(est, level)       # idempotent
    assert (tmp_path / "s" / "state.json").stat().st_size + ((tmp_path / "s" / "arrays.npz").stat().st_size if arrays else 0) == tr.state_bytes(est, level)


def test_import_then_continue_equals_continue():
    x, y, g = data()
    bl = blocks(x, y, g, 4)
    for mode in ("persistent_replay", "persistent"):
        factory = make(mode)
        a = factory()
        for b in bl[:2]:
            a.partial_fit(*b)
        b_, _ = tr.boundary(a, "full", factory)
        a.partial_fit(*bl[2])
        b_.partial_fit(*bl[2])
        assert a.learner_.deployed.structure_signature() == b_.learner_.deployed.structure_signature()
        assert np.array_equal(a.predict_proba(x), b_.predict_proba(x))
        assert np.array_equal(a.learner_.H, b_.learner_.H)


# ------------------------------------------------------------------ leakage: undeclared fields cannot influence the next update
def _poison(est, level):
    """Overwrite every field NOT declared at `level` in the live object with garbage."""
    L = est.learner_
    rng = np.random.default_rng(0)
    if level in ("none", "tree", "tree_struct", "population"):
        L.H = rng.random(L.H.shape) * 1e3
        L.archive_uids = [ind.uid for ind in L.population]
        for ind in L.population:
            ind.fitness_history = [dict(cohort=0, n_block=10 ** 6, fit_blk=-1.0, fit_comb=-1.0, err_bal_cv=0.0, cons_aligned=1.0,
                                        exposure_after=1, is_prospective=False)]
    if level != "full" and L.replay_ranks is not None:
        L.replay_ranks = rng.integers(0, 50, size=L.replay_ranks.shape).astype(np.uint16)
        L.replay_y = rng.integers(0, 2, size=L.replay_y.shape).astype(np.uint8)
    if level in ("none", "tree", "tree_struct"):
        for ind in L.population:
            if ind is not L.deployed:
                ind.nodes, ind.leaf_counts = L.deployed.nodes, L.deployed.leaf_counts


@pytest.mark.parametrize("level", ["tree", "population", "population_pairs"])
@pytest.mark.parametrize("mode", ["pop_only", "persistent", "persistent_replay"])
def test_poisoned_undeclared_state_does_not_leak(level, mode):
    x, y, g = data()
    bl = blocks(x, y, g)
    factory = make(mode)
    sigs = []
    for poison in (False, True):
        est = factory()
        est.partial_fit(*bl[0])
        if poison:
            _poison(est, level)
        est, _ = tr.boundary(est, level, factory)
        est.partial_fit(*bl[1])
        sigs.append((est.learner_.deployed.structure_signature(), est.predict_proba(x).tobytes(), est.learner_.H.tobytes(),
                     [i.structure_signature() for i in est.learner_.population]))
    assert sigs[0] == sigs[1]


@pytest.mark.parametrize("level", ["tree", "tree_struct", "population", "population_pairs", "full"])
def test_inplace_strip_equals_export_import(level):
    x, y, g = data()
    bl = blocks(x, y, g)
    factory = make("persistent_replay")
    out = []
    for how in ("inplace", "boundary"):
        est = factory()
        est.partial_fit(*bl[0])
        if how == "inplace":
            tr.strip_state(est, level)
        else:
            est, _ = tr.boundary(est, level, factory)
        est.partial_fit(*bl[1])
        out.append((est.learner_.deployed.structure_signature(), est.predict_proba(x).tobytes()))
    assert out[0] == out[1]


def test_no_pickle_in_state(tmp_path):
    est = trained()
    meta, arrays = tr.export_state(est, "full")
    tr.write_state(meta, arrays, tmp_path)
    raw = (tmp_path / "arrays.npz").read_bytes()
    assert b"pickle" not in raw.lower()
    with np.load(tmp_path / "arrays.npz", allow_pickle=False) as z:
        assert set(z.files) == {"H", "replay_ranks", "replay_y", "replay_groups"}


# ------------------------------------------------------------------ continuity
def test_continuity_identity_and_named_tree():
    est = trained()
    x = data()[0]
    c = cont.continuity(est, est, x)
    assert c["gene_jaccard"] == 1 and c["pair_jaccard"] == 1 and c["root_same"] == 1 and c["path_agreement"] == 1 and c["preserved_test_frac"] == 1
    d = cont.tree_dict(est)
    root = d["nodes"][0]
    assert root["kind"] in ("split", "leaf") and (root["kind"] == "leaf" or root["tests"][0]["hi"].startswith("x"))
    json.dumps(d)

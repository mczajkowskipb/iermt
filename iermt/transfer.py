"""Declared transferable states for source-data-free incremental learning.

Levels L0-L4 (what survives a cohort/block boundary):

    none              L0: nothing but the declared feature map (scratch)
    tree              L1: the deployed tree: tests, default children, node class counts (aggregate)
    tree_struct       L1s (diagnostic): the deployed tree structure only (all counts zeroed)
    population        L2: every tree of the population (structure + node counts)
    population_pairs  L3: population + decayed pair table H + fitness stamps + protected-archive ids
    full              L4: population_pairs + the 64-row rank-compressed replay buffer (sample-level)

``strip_state`` physically deletes everything not declared; ``export_state`` / ``import_state`` serialise the declared
state without pickle (JSON for the model, NPZ for dense arrays; tests are signed edge ids over the declared panel
column names); ``state_bytes`` is the measured size of that serialisation.
"""
import copy
import io
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import LabelEncoder

from .learner import Individual, SplitNode

LEVELS = ("none", "tree", "tree_struct", "population", "population_pairs", "full")
FORMAT = "iermt-state-1"


def _core(obj):
    if hasattr(obj, "learner_"):
        return obj.learner_
    if hasattr(obj, "deployed") and hasattr(obj, "population") and not isinstance(obj.population, (int, np.integer)):
        return obj                                        # a bare learner
    raise ValueError("the estimator is not fitted: there is no learner state to strip, export or measure")


def _check(level):
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")


def _zero_counts(ind):
    ind.exposure = 0
    for nid in ind.leaf_counts:
        ind.leaf_counts[nid] = np.zeros_like(ind.leaf_counts[nid])
    for sn in ind.nodes.values():
        sn.k_hist = np.zeros_like(sn.k_hist)
        sn.ab_routes = np.zeros_like(sn.ab_routes)
        sn.ab_ag_num = sn.ab_ag_den = sn.ab_n = sn.node_exposure = 0
        sn.ab_m_sum = 0.0


def strip_state(obj, level):
    """Delete, in place, everything that ``level`` does not declare. ``obj`` is an estimator with ``learner_`` or a learner.

    The declared feature map of an estimator (columns_, medians_, feature names, classes) is kept at every level.
    Telemetry (event_log) and per-individual transient evaluation caches are always cleared.
    """
    _check(level)
    L = _core(obj)
    L.event_log = []
    for ind in L.population:
        ind._clear_transient()
    if level == "none":
        L.population, L.deployed, L.H = [], None, None
        L.archive_uids = []
        L.replay_ranks = L.replay_y = None
        if hasattr(L, "replay_groups"):
            L.replay_groups = None
        L.k, L._next_uid = 0, 1
        return obj
    if level in ("tree", "tree_struct"):
        L.population = [L.deployed]
    if level in ("tree", "tree_struct", "population"):
        L.H, L.archive_uids = None, []
        for ind in L.population:
            ind.fitness_history = []
    if level != "full":
        L.replay_ranks = L.replay_y = None
        if hasattr(L, "replay_groups"):
            L.replay_groups = None
    if level == "tree_struct":
        _zero_counts(L.deployed)
    if level == "population_pairs":
        live = {ind.uid for ind in L.population}
        L.archive_uids = [u for u in L.archive_uids if u in live]
    return obj


# ----------------------------------------------------------------------------------------------- serialisation
def _arr(a):
    a = np.asarray(a)
    return {"t": str(a.dtype), "d": a.tolist()}


def _unarr(d):
    return np.asarray(d["d"], dtype=np.dtype(d["t"]))


def _node(sn):
    return {"p": list(sn.preds), "dc": sn.default_child, "kh": _arr(sn.k_hist), "abr": _arr(sn.ab_routes),
            "an": sn.ab_ag_num, "ad": sn.ab_ag_den, "ms": float(sn.ab_m_sum), "n": sn.ab_n, "ne": sn.node_exposure}


def _individual(ind):
    return {"uid": ind.uid, "cc": ind.created_cohort, "exp": ind.exposure, "flag": ind.exact_flag,
            "nodes": {str(k): _node(v) for k, v in ind.nodes.items()},
            "leaf": {str(k): _arr(v) for k, v in ind.leaf_counts.items()},
            "hist": ind.fitness_history}


def tree_named(est, ind=None):
    """Tests of a tree as readable relations: {node_id: [(gene_hi, gene_lo, signed_edge_id), ...]}."""
    L = _core(est)
    names = np.asarray(est.feature_names_in_)[est.columns_]
    edges = L._get_edges()
    ind = L.deployed if ind is None else ind
    out = {}
    for nid, sn in sorted(ind.nodes.items()):
        rel = []
        for s in sn.preds:
            a, b = edges[abs(s) - 1]
            if s < 0:
                a, b = b, a
            rel.append((str(names[a]), str(names[b]), int(s)))
        out[int(nid)] = rel
    return out


def _model_sections(est, stripped):
    """JSON-able sections of the declared state (what the stripped copy still holds)."""
    L = _core(stripped)
    sec = {"learner": {"P": L.P, "n_classes": L.n_classes, "k": L.k, "next_uid": L._next_uid,
                       "deployed_uid": None if L.deployed is None else L.deployed.uid,
                       "archive_uids": [int(u) for u in L.archive_uids]},
           "population": [_individual(i) for i in L.population]}
    if hasattr(stripped, "learner_"):
        sec["feature_map"] = {"classes": np.asarray(stripped.classes_).tolist(), "columns": [int(c) for c in stripped.columns_],
                              "medians": [float(m) for m in stripped.medians_],
                              "panel_names": [str(n) for n in np.asarray(stripped.feature_names_in_)[stripped.columns_]],
                              "n_features_in": int(stripped.n_features_in_)}
        if L.deployed is not None:
            sec["deployed_tests_named"] = {str(k): v for k, v in tree_named(stripped).items()}
    return sec


def _arrays(stripped):
    L = _core(stripped)
    out = {}
    if L.H is not None:
        out["H"] = np.ascontiguousarray(L.H)
    if L.replay_ranks is not None:
        out["replay_ranks"] = L.replay_ranks
        out["replay_y"] = L.replay_y
        out["replay_groups"] = np.asarray(L.replay_groups)
    return out


def export_state(obj, level):
    """Return (meta, arrays): the declared state at ``level`` as plain JSON-able dicts and NumPy arrays (no pickle)."""
    _check(level)
    tmp = strip_state(copy.deepcopy(obj), level)
    L = _core(tmp)
    meta = {"format": FORMAT, "level": level, **_model_sections(obj, tmp)}
    meta["has_H"] = L.H is not None
    meta["has_replay"] = L.replay_ranks is not None
    return meta, _arrays(tmp)


def _npz_bytes(arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def state_bytes(obj, level, detail=False):
    """Measured serialised size (bytes) of the declared state at ``level`` (JSON text + uncompressed NPZ)."""
    meta, arrays = export_state(obj, level)
    js = json.dumps(meta, separators=(",", ":")).encode()
    npz = _npz_bytes(arrays) if arrays else b""
    total = len(js) + len(npz)
    if not detail:
        return total
    parts = {"json_total": len(js), "npz_total": len(npz), "total": total,
             "model_json": len(json.dumps(meta["population"], separators=(",", ":"))),
             "feature_map_json": len(json.dumps(meta.get("feature_map", {}), separators=(",", ":"))),
             "H_raw": int(arrays["H"].nbytes) if "H" in arrays else 0,
             "replay_raw": int(sum(arrays[k].nbytes for k in arrays if k.startswith("replay")))}
    return parts


def write_state(meta, arrays, directory):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    (d / "state.json").write_text(json.dumps(meta, separators=(",", ":")))
    if arrays:
        np.savez(d / "arrays.npz", **arrays)
    return d


def read_state(directory):
    d = Path(directory)
    meta = json.loads((d / "state.json").read_text())
    arrays = {}
    if (d / "arrays.npz").exists():
        with np.load(d / "arrays.npz", allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
    return meta, arrays


def import_state(meta, arrays, estimator):
    """Load a declared state into a fresh, configured estimator (hyperparameters come from ``estimator``, not from the state)."""
    if meta.get("format") != FORMAT:
        raise ValueError("unknown state format")
    fm = meta.get("feature_map")
    if fm is None:
        raise ValueError("state has no feature map (it was exported from a bare learner)")
    est = estimator
    lm = meta["learner"]
    if int(lm["n_classes"]) != len(fm["classes"]):
        raise ValueError(f"inconsistent state: {lm['n_classes']} classes in the learner section, {len(fm['classes'])} in the feature map")
    if lm["deployed_uid"] is not None and all(d["uid"] != lm["deployed_uid"] for d in meta["population"]):
        raise ValueError("inconsistent state: the deployed tree is not among the trees of the state")
    est.encoder_ = LabelEncoder()
    est.encoder_.classes_ = np.asarray(fm["classes"])
    est.classes_ = est.encoder_.classes_
    est.columns_ = np.asarray(fm["columns"], dtype=np.int64)
    est.medians_ = np.asarray(fm["medians"], dtype=np.float64)
    est.n_features_in_ = int(fm["n_features_in"])
    names = np.full(est.n_features_in_, "", dtype=object)       # only the declared panel names are part of the state
    names[est.columns_] = fm["panel_names"]
    est.feature_names_in_ = names.astype(str)
    L = est._make_learner(int(lm["P"]), int(lm["n_classes"]))
    L.k, L._next_uid = int(lm["k"]), int(lm["next_uid"])
    pop = []
    for d in meta["population"]:
        nodes = {}
        for k, n in d["nodes"].items():
            sn = SplitNode(n["p"], n["dc"], L.n_classes)
            sn.k_hist, sn.ab_routes = _unarr(n["kh"]), _unarr(n["abr"])
            sn.ab_ag_num, sn.ab_ag_den, sn.ab_m_sum, sn.ab_n, sn.node_exposure = n["an"], n["ad"], n["ms"], n["n"], n["ne"]
            nodes[int(k)] = sn
        ind = Individual(d["uid"], d["cc"], nodes, n_classes=L.n_classes)
        ind.exposure, ind.exact_flag = d["exp"], d["flag"]
        ind.leaf_counts = {int(k): _unarr(v) for k, v in d["leaf"].items()}
        ind.fitness_history = [dict(h) for h in d["hist"]]
        pop.append(ind)
    L.population = pop
    L.deployed = next((i for i in pop if i.uid == lm["deployed_uid"]), None)
    L.archive_uids = [int(u) for u in lm["archive_uids"]]
    L.H = arrays["H"].copy() if "H" in arrays else None
    if "replay_ranks" in arrays:
        L.replay_ranks, L.replay_y = arrays["replay_ranks"].copy(), arrays["replay_y"].copy()
        L.replay_groups = arrays["replay_groups"].copy()
    est.learner_ = L
    est.n_features_used_ = L.panel_genes() if L.deployed is not None else 0
    return est


def boundary(est, level, make_estimator, via_disk=None):
    """Cross a cohort/block boundary: export the declared state, discard the model object, import into a new estimator.

    Nothing except the exported state (and the hyperparameters of ``make_estimator()``) reaches the next update.
    Returns (new_estimator, state_bytes).
    """
    meta, arrays = export_state(est, level)
    size = len(json.dumps(meta, separators=(",", ":")).encode()) + (len(_npz_bytes(arrays)) if arrays else 0)
    if via_disk is not None:
        write_state(meta, arrays, via_disk)
        meta, arrays = read_state(via_disk)
    return import_state(meta, arrays, make_estimator()), size

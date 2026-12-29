"""Harness tests on a SYNTHETIC three-cohort scenario generated here (not real data, not used for any scientific statement)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import common  # noqa: E402
import cohorts_run  # noqa: E402
import streams  # noqa: E402

SMALL = dict(alpha_size=0.02, population=10, max_generations=6, min_generations=1, patience=None)


def make_scenario(root, name="SYNTHETIC_SCEN", G=90, sizes=(60, 70, 50)):
    """Cohorts share the relation gene3 > gene7 (class signal) but differ by a cohort-specific additive/multiplicative scale (platform shift)."""
    d = Path(root) / name
    d.mkdir(parents=True)
    np.save(d / "genes.npy", np.array([f"SYN{i:03d}" for i in range(G)]))
    for c, (n, scale, shift) in enumerate(zip(sizes, (1.0, 2.5, 0.5), (0.0, 3.0, -1.0))):
        rng = np.random.default_rng(100 + c)
        y = np.r_[np.zeros(n // 2), np.ones(n - n // 2)].astype(np.int8)
        x = rng.normal(size=(n, G))
        x[:, 3] += 1.5 * (y - 0.5)
        x[:, 7] -= 1.5 * (y - 0.5)
        x[0, 5] = np.nan
        np.savez(d / f"COH{c}.npz", x=(x * scale + shift).astype(np.float32), y=y, groups=np.arange(n))
    return name, ["COH0", "COH1", "COH2"]


def job(root, name, cohorts, order, arm, seed=1):
    return dict(job_id=f"{name}__{'-'.join(order)}__{arm}", scenario=name, all_cohorts=cohorts, order=list(order), split_seed=seed, seed=seed, arm=arm,
                cohorts_root=str(root), options=SMALL)


def test_split_is_patient_level_stratified_and_seeded():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 80)
    g = np.repeat(np.arange(40), 2)               # two rows per patient, same label
    y = np.repeat(y[:40], 2)
    a1, b1 = cohorts_run.split_patients(y, g, 5, "X")
    a2, b2 = cohorts_run.split_patients(y, g, 5, "X")
    assert np.array_equal(a1, a2) and not set(g[a1]) & set(g[b1]) and len(a1) + len(b1) == 80
    assert abs(len(set(g[a1])) - 24) <= 1
    assert abs(y[a1].mean() - y.mean()) < 0.15 and 0 < y[b1].mean() < 1
    a3, _ = cohorts_run.split_patients(y, g, 6, "X")
    assert not np.array_equal(a1, a3)


def test_orders_follow_frozen_policy():
    assert cohorts_run.orders(["a", "b"]) == [("a", "b"), ("b", "a")]
    o3 = cohorts_run.orders(["a", "b", "c"])
    assert len(o3) == 6 and len(set(o3)) == 6 and all(len(set(x)) == 2 for x in o3)
    o4 = cohorts_run.orders(list("abcd"))
    assert len(o4) == 8 and len(set(o4)) == 8 and all(len(set(x)) == 3 for x in o4)
    assert [t[0] for t in o4].count("a") == 2 and all([t[0] for t in o4].count(c) == 2 for c in "abcd")
    unseen = [next(c for c in "abcd" if c not in t) for t in o4]
    assert all(unseen.count(c) == 2 for c in "abcd")
    assert o4 == cohorts_run.orders(list("dcba"))            # fixed-seed draw, independent of input order


def test_six_scenarios_with_18_cohorts():
    import pandas as pd
    root = Path(__file__).resolve().parents[1]
    pol = json.load(open(root / "configs" / "cohort_scenarios.json"))
    got = dict(cohorts_run.apply_policy(pd.read_csv(root / "data" / "scenarios.csv"), pol))
    table = pd.read_csv(root / "data" / "cohorts.csv")
    assert len(got) == 6 and sum(map(len, got.values())) == 18 == len(table) and table.n_patients.sum() == 3141
    assert all(sorted(c) == sorted(table[table.scenario_id == s].accession) for s, c in got.items())


@pytest.mark.parametrize("arm", list(common.ARMS) + common.REFS)
def test_every_arm_runs_on_synthetic_scenario(tmp_path, arm):
    name, cohorts = make_scenario(tmp_path)
    r = cohorts_run.run(job(tmp_path, name, cohorts, ("COH0", "COH1"), arm))
    h = r["history"]
    assert len(h) == 2 and set(h[0]["ba"]) == set(cohorts)
    assert h[1]["seen"] == ["COH0", "COH1"] and h[1]["unseen_ba"] is not None and h[0]["old_ba"] is None
    for key in ("seen_ba", "new_ba", "state_bytes", "ind_evals", "gens", "cpu_update", "internal_nodes", "inputs", "forgetting", "harmful_old", "repaired_old"):
        assert key in h[1], key
    if arm in common.IERMT_ARMS and not arm.startswith("Frozen"):
        assert h[1]["gens"] > 0 and h[1]["ind_evals"] > 0
    if arm == "Frozen":
        assert h[1]["gens"] == 0 and h[1]["updated"] is False
    json.dumps(r, default=float)


def test_a2_warm_start_used_and_state_sizes_ordered(tmp_path):
    name, cohorts = make_scenario(tmp_path)
    res = {a: cohorts_run.run(job(tmp_path, name, cohorts, ("COH0", "COH1"), a)) for a in ("L0", "L1", "L2", "L3", "L4", "Refit")}
    sb = {a: r["history"][0]["state_bytes"] for a, r in res.items()}
    assert res["L1"]["history"][1]["warm_filled"] + res["L1"]["history"][1]["warm_fallback"] == SMALL["population"] - 1
    assert sb["L0"] < sb["L1"] < sb["L2"] < sb["L3"] <= sb["L4"]


def test_feature_map_from_first_cohort_adaptation_pool_only(tmp_path):
    from iermt.screen import fit_screen
    name, cohorts = make_scenario(tmp_path)
    g = cohorts_run.np.load(Path(tmp_path) / name / "genes.npy")
    x, y, gr = cohorts_run.load_cohort(tmp_path, name, "COH1", cohorts)
    ia, ib = cohorts_run.split_patients(y, gr, 1, "COH1")
    cols, _ = fit_screen(x[ia], y[ia], 400, 2)
    arm = common.make_arm("L4", 1, SMALL, names=g)
    arm.update(x[ia], y[ia], gr[ia])
    assert np.array_equal(arm.est.columns_, cols)


def test_assessment_pool_never_enters_adaptation(tmp_path, monkeypatch):
    """Record every row an arm is updated on; none may belong to an assessment patient."""
    name, cohorts = make_scenario(tmp_path)
    seen_rows = []
    orig = common.IermtArm.update

    def spy(self, x, y, g):
        seen_rows.append(np.asarray(x[:, 3]).copy())
        return orig(self, x, y, g)

    monkeypatch.setattr(common.IermtArm, "update", spy)
    cohorts_run.run(job(tmp_path, name, cohorts, ("COH0", "COH1"), "L4"))
    assess = {}
    for c in ("COH0", "COH1"):
        x, y, g = cohorts_run.load_cohort(tmp_path, name, c, cohorts)
        ia, ib = cohorts_run.split_patients(y, g, 1, c)
        assess[c] = set(np.round(x[ib, 3], 5).tolist())
        assert not (set(g[ia]) & set(g[ib]))
    flat = [set(np.round(a, 5).tolist()) for a in seen_rows]
    assert not (flat[0] & assess["COH0"]) and not (flat[1] & assess["COH1"])


def test_checkpoint_resume_and_done_marker(tmp_path):
    name, cohorts = make_scenario(tmp_path / "coh")
    jobs = [job(tmp_path / "coh", name, cohorts, ("COH0", "COH1"), a) for a in ("Frozen", "L0")]
    out = tmp_path / "out"
    assert common.run_pool(jobs, cohorts_run.run, out, 2, "t") == 0
    assert (out / "DONE").exists() and len(common.finished_ids(out / "results.jsonl")) == 2
    (out / "DONE").unlink()
    lines = (out / "results.jsonl").read_text().splitlines()
    (out / "results.jsonl").write_text(lines[0] + "\n" + lines[1][:30])        # one torn line
    n_before = len(common.finished_ids(out / "results.jsonl"))
    assert n_before == 1
    assert common.run_pool(jobs, cohorts_run.run, out, 2, "t") == 0
    assert (out / "DONE").exists() and len(common.finished_ids(out / "results.jsonl")) == 2


def test_stream_harness_small(tmp_path):
    x = np.random.default_rng(3).normal(size=(120, 20))
    y = (x[:, 0] > x[:, 1]).astype(int)
    g = np.arange(120)
    idx = np.random.default_rng(4).permutation(120)
    lengths = [15, 15, 15, 15, 15, 15, 15, 15]
    np.savez(tmp_path / "S__1__IID.npz", x=x[idx], y=y[idx], g=g[idx], lengths=lengths)
    j = dict(job_id="S", task="S", split=1, schedule="IID", arm="L1", seed=1, partition=str(tmp_path / "S__1__IID.npz"), options=SMALL)
    r = streams.run(j)
    assert len(r["history"]) == 4 and "pair_jaccard" in r["history"][1] and len(r["pred"][3]) == 4


# Values recorded with the research scripts that this harness was renamed from (same synthetic scenario, order COH0-COH1-COH2,
# seed 42001, SMALL options): per step [seen_ba, new_ba, internal_nodes, ind_evals, gens]. 'L1p03' is the exploratory tether arm.
RECORDED = {
    "Frozen": [[0.791666666667, 0.791666666667, 1, 58, 6], [0.770833333333, 0.75, 1, 0, 0], [0.747222222222, 0.7, 1, 0, 0]],
    "L0": [[0.791666666667, 0.791666666667, 1, 58, 6], [0.85119047619, 0.785714285714, 1, 58, 6], [0.715476190476, 0.7, 1, 58, 6]],
    "L1": [[0.791666666667, 0.791666666667, 1, 58, 6], [0.714285714286, 0.678571428571, 1, 58, 6], [0.735317460317, 0.7, 1, 58, 6]],
    "L2": [[0.791666666667, 0.791666666667, 1, 58, 6], [0.827380952381, 0.821428571429, 1, 58, 6], [0.872619047619, 0.85, 1, 58, 6]],
    "L4": [[0.791666666667, 0.791666666667, 1, 58, 6], [0.785714285714, 0.821428571429, 1, 58, 6], [0.77380952381, 0.75, 1, 58, 6]],
    "Refit": [[0.791666666667, 0.791666666667, 1, 58, 6], [0.714285714286, 0.678571428571, 1, 58, 6], [0.844047619048, 0.8, 1, 58, 6]],
    "L1p03": [[0.791666666667, 0.791666666667, 1, 58, 6], [0.633928571429, 0.642857142857, 2, 58, 6], [0.791666666667, 0.75, 1, 58, 6]],
    "CARTnewest": [[0.833333333333, 0.833333333333, 5, 0, 0], [0.458333333333, 0.5, 5, 0, 0], [0.608333333333, 0.7, 3, 0, 0]],
}


@pytest.mark.parametrize("arm", list(RECORDED))
def test_numbers_equal_those_of_the_research_scripts(tmp_path, arm):
    import streams_penalty  # noqa: F401  (registers the exploratory tether arms)
    name, cohorts = make_scenario(tmp_path)
    r = cohorts_run.run(job(tmp_path, name, cohorts, ("COH0", "COH1", "COH2"), arm, seed=42001))
    got = [[round(h["seen_ba"], 12), round(h["new_ba"], 12), h["internal_nodes"], h["ind_evals"], h["gens"]] for h in r["history"]]
    assert got == RECORDED[arm]


# ------------------------------------------------------------------ patient-id offsets and the DONE rule
def test_cohort_offsets_are_unique_within_a_scenario_and_keep_the_earlier_order():
    import zlib
    legacy = lambda c: zlib.crc32(c.encode()) % 1000 + 1  # noqa: E731
    colliding = ["GSE27262", "GSE87340", "GSE19804"]
    assert legacy("GSE27262") == legacy("GSE87340")                              # the earlier offset merged the patient groups of these two cohorts
    off = cohorts_run.cohort_offsets(colliding)
    assert len(set(off.values())) == 3 and all(v % 1_000_000 == 0 and v > 0 for v in off.values())
    for cohorts in (["GSE44076", "GSE44861", "TCGA_COAD"], ["GSE7390", "GSE21653", "GSE42568", "GSE41998"], ["COH0", "COH1", "COH2"]):
        new = cohorts_run.cohort_offsets(cohorts)
        assert sorted(cohorts, key=new.get) == sorted(cohorts, key=legacy)       # same order as before, hence the same fold assignment and numerics


def test_patient_ids_do_not_collide_across_the_cohorts_of_a_scenario(tmp_path):
    name, cohorts = make_scenario(tmp_path)
    ids = [set(cohorts_run.load_cohort(tmp_path, name, c, cohorts)[2].tolist()) for c in cohorts]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def _ok_job(job):
    return dict(job_id=job["job_id"])


def test_done_marker_is_decided_by_job_ids_not_by_their_number(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "results.jsonl").write_text("".join(json.dumps(dict(job_id=f"other{i}", status="ok")) + "\n" for i in range(2)))   # two finished jobs of another job set
    jobs = [dict(job_id="a"), dict(job_id="b")]
    assert common.run_pool(jobs, _ok_job, out, 1, "t") == 0
    assert (out / "DONE").exists()                                                # all of this job set finished although 4 ids are on file
    (out / "DONE").unlink()
    lines = (out / "results.jsonl").read_text().splitlines()
    (out / "results.jsonl").write_text("\n".join(l for l in lines if '"a"' not in l) + "\n")
    assert common.run_pool(jobs + [dict(job_id="c")], _ok_job, out, 1, "t") == 0 and (out / "DONE").exists()

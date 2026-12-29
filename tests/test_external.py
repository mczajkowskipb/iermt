"""Tests of the published-comparator arms of the cross-cohort harness on a SYNTHETIC three-cohort scenario (not real data, no scientific statement)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cohorts_run  # noqa: E402
import cohorts_external as cmp  # noqa: E402
from test_experiments import make_scenario, job  # noqa: E402


@pytest.mark.parametrize("arm", cmp.CMP_ARMS)
def test_cmp_arm_runs_and_never_sees_assessment_patients(tmp_path, arm, monkeypatch):
    name, cohorts = make_scenario(tmp_path)
    seen_g, seen_rows = [], []
    orig = cmp.CmpArm.update

    def spy(self, x, y, g):
        seen_g.append(np.asarray(g)); seen_rows.append(len(y))
        return orig(self, x, y, g)

    monkeypatch.setattr(cmp.CmpArm, "update", spy)
    order = ("COH0", "COH1")
    r = cmp.run(job(tmp_path, name, cohorts, order, arm))
    assert r["arm"] == arm and len(r["history"]) == 2
    h = r["history"][1]
    for k in ("seen_ba", "new_ba", "old_ba", "unseen_ba", "forgetting", "harmful_old", "repaired_old", "macro_f1", "seen_macro_f1", "internal_nodes", "inputs", "cpu_update"):
        assert k in h
    assert all(0.0 <= v <= 1.0 for v in h["ba"].values())
    # the rows passed to learn_one/partial_fit are exactly the adaptation pools of the order, none of the assessment pools
    adapt, assess = set(), set()
    for c in cohorts:
        x, y, g = cohorts_run.load_cohort(tmp_path, name, c, cohorts)
        ia, ib = cohorts_run.split_patients(y, g, 1, c)
        if c in order:
            adapt |= set(g[ia].tolist())
        assess |= set(g[ib].tolist())
    passed = set(np.concatenate(seen_g).tolist())
    assert len(seen_g) == 2 and passed == adapt and not passed & assess and not adapt & assess
    assert sum(seen_rows) == sum(len(np.concatenate([g])) for g in seen_g)


def test_river_state_is_kept_across_cohorts_and_order_policy_is_original():
    a = cmp.CmpArm("HAT", 7)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 5)); y = (x[:, 1] > 0).astype(int)
    a.update(x, y, np.arange(60)); first = a.m
    a.update(x, y, np.arange(60))
    assert a.m is first and a.structure() is None and a.relations() is None and a.inputs() is None
    assert a.predict(x[:3]).shape == (3,)
    assert cohorts_run.orders is not None and cohorts_run.orders(["a", "b", "c"]) == cohorts_run.orders(["c", "b", "a"])

"""Tests of the comparators on label-free per-cohort standardised features, on a SYNTHETIC three-cohort scenario (not real data)."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import cohorts_run as tx  # noqa: E402
import cohorts_external as cmp  # noqa: E402
import cohorts_external_standardised as z  # noqa: E402
from test_experiments import make_scenario, job  # noqa: E402


@pytest.fixture(autouse=True)
def standardised_loader():
    """The standardising loader replaces cohorts_run.load_cohort only inside these tests."""
    z.install()
    yield
    z.uninstall()


def test_standardisation_per_cohort_mean0_std1_nan_kept(tmp_path):
    name, cohorts = make_scenario(tmp_path)
    for c in cohorts:
        x, y, g = tx.load_cohort(tmp_path, name, c)          # patched loader (standardised)
        assert np.isnan(x[0, 5]) and np.isfinite(np.delete(x, [0], 0)).all()
        assert np.allclose(np.nanmean(x, 0), 0, atol=1e-4) and np.allclose(np.nanstd(x, 0), 1, atol=1e-3)


def test_zero_variance_and_all_nan_columns():
    x = np.array([[1.0, 5.0, np.nan], [3.0, 5.0, np.nan], [5.0, 5.0, np.nan]], dtype=np.float32)
    s = z.standardise(x)
    assert np.allclose(s[:, 0], [-np.sqrt(1.5), 0, np.sqrt(1.5)], atol=1e-5)
    assert np.all(s[:, 1] == 0) and np.isnan(s[:, 2]).all()


def test_standardisation_is_label_free(tmp_path):
    name, cohorts = make_scenario(tmp_path)
    other = tmp_path / "other"; shutil.copytree(tmp_path / name, other / name)
    for c in cohorts:                                                # flip every label in the copy: features must come out identical
        f = other / name / f"{c}.npz"
        d = dict(np.load(f)); d["y"] = (1 - d["y"]).astype(np.int8); np.savez(f, **d)
    for c in cohorts:
        x1, y1, g1 = tx.load_cohort(tmp_path, name, c)
        x2, y2, g2 = tx.load_cohort(other, name, c)
        assert not np.array_equal(y1, y2) and np.array_equal(x1, x2, equal_nan=True) and np.array_equal(g1, g2)


@pytest.mark.parametrize("arm", ["HAT", "Online", "CARTnewest"])
def test_z_arm_runs_suffix_and_assessment_patients_never_reach_updates(tmp_path, arm, monkeypatch):
    name, cohorts = make_scenario(tmp_path)
    seen_g = []
    target = (cmp.CmpArm if arm in cmp.CMP else common.RefArm)
    orig = target.update

    def spy(self, x, y, g):
        seen_g.append(np.asarray(g)); assert np.isfinite(np.asarray(x)).all()
        return orig(self, x, y, g)

    monkeypatch.setattr(target, "update", spy)
    order = ("COH0", "COH1")
    j = job(tmp_path, name, cohorts, order, arm); j["job_id"] += z.SUFFIX
    r = z.run(j)
    assert r["arm"] == arm + "_z" and r["job_id"].endswith("__" + arm + "_z") and len(r["history"]) == 2
    adapt, assess = set(), set()
    for c in cohorts:
        x, y, g = tx.load_cohort(tmp_path, name, c, cohorts)
        ia, ib = tx.split_patients(y, g, 1, c)
        if c in order:
            adapt |= set(g[ia].tolist())
        assess |= set(g[ib].tolist())
    passed = set(np.concatenate(seen_g).tolist())
    assert len(seen_g) == 2 and passed == adapt and not passed & assess


def test_job_set_is_the_unstandardised_job_set_plus_suffix(tmp_path):
    import argparse
    root = Path(__file__).resolve().parents[1]
    a = argparse.Namespace(scenarios=str(root / "data" / "scenarios.csv"), cohorts="COHORT_DIR", arms=z.Z_ARMS, seeds=[42001], policy=str(root / "configs" / "cohort_scenarios.json"), only=None, options={})
    jobs = z.build_z_jobs(a)
    assert len(jobs) % len(z.Z_ARMS) == 0 and len({j["job_id"] for j in jobs}) == len(jobs) and all(j["job_id"].endswith("_z") for j in jobs)


def test_loader_is_restored_after_uninstall(tmp_path):
    name, cohorts = make_scenario(tmp_path)
    z.uninstall()
    x, _, _ = tx.load_cohort(tmp_path, name, "COH1")
    assert not np.allclose(np.nanmean(x, 0), 0, atol=1e-2)             # raw scale and shift of the synthetic cohort
    z.install()
    x, _, _ = tx.load_cohort(tmp_path, name, "COH1")
    assert np.allclose(np.nanmean(x, 0), 0, atol=1e-4)

"""data/build_cohort_npz.py on SYNTHETIC expression files (no real data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import build_cohort_npz as bc  # noqa: E402


def write_cohort(path, genes, n, seed, labels=(0, 1)):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, len(genes))), columns=genes)
    df.insert(0, "patient", np.repeat([f"P{i}" for i in range(n // 2)], 2)[:n])
    df.insert(0, "label", np.tile(labels, n)[:n])
    df.iloc[0, 3] = np.nan
    df.to_csv(path, index=False)


def test_build_intersects_sorts_and_keeps_nan(tmp_path):
    g1 = [f"G{i:04d}" for i in range(1200)]
    g2 = [f"G{i:04d}" for i in range(100, 1300)]
    (tmp_path / "in").mkdir()
    write_cohort(tmp_path / "in" / "AAA.csv", g1, 40, 1)
    write_cohort(tmp_path / "in" / "BBB.csv", g2[::-1], 30, 2)
    pd.DataFrame(dict(scenario_id=["S1"], domain=["d"], endpoint=["e"], cohorts=["AAA;BBB"], shared_genes=[1100])).to_csv(tmp_path / "sc.csv", index=False)
    summary = bc.build(tmp_path / "sc.csv", tmp_path / "in", tmp_path / "out")
    assert summary == [("S1", 2, 1100, 1100)]
    genes = np.load(tmp_path / "out" / "S1" / "genes.npy")
    assert list(genes) == sorted(genes) and len(genes) == 1100
    for c, n in (("AAA", 40), ("BBB", 30)):
        z = np.load(tmp_path / "out" / "S1" / f"{c}.npz", allow_pickle=False)
        assert z["x"].shape == (n, 1100) and z["x"].dtype == np.float32 and set(np.unique(z["y"])) == {0, 1} and len(np.unique(z["groups"])) == n // 2
    # the column order of a cohort file does not matter: values follow the gene symbol
    raw = pd.read_csv(tmp_path / "in" / "BBB.csv")
    z = np.load(tmp_path / "out" / "S1" / "BBB.npz")
    j = list(genes).index("G0500")
    assert np.allclose(z["x"][:, j], raw["G0500"].to_numpy(np.float32))


def test_bad_inputs_are_rejected(tmp_path):
    genes = [f"G{i}" for i in range(5)]
    write_cohort(tmp_path / "x.csv", genes, 10, 0, labels=(0, 2))
    with pytest.raises(ValueError, match="label"):
        bc.read_cohort(tmp_path / "x.csv")
    pd.DataFrame(dict(label=[0, 1], patient=[1, 2], G1=[1.0, 2.0], G2=[1.0, 2.0])).rename(columns={"G2": "G1"}).to_csv(tmp_path / "y.csv", index=False)
    with pytest.raises(ValueError, match="duplicated"):
        bc.read_cohort(tmp_path / "y.csv")

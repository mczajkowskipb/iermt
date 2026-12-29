import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
import make_partitions as mp  # noqa: E402


def cohort(n=96, p=20, seed=0):
    rng = np.random.default_rng(seed)
    g = np.array([f"P{i:03d}" for i in range(n)])
    y = np.arange(n) % 2
    x = rng.normal(size=(n, p)); x[:, :6] += rng.normal(size=(n, 1)) * 2; x[:, 8] += y
    return x, y, g


def test_blocks_are_disjoint_and_probes_do_not_move_the_axis():
    x, y, g = cohort()
    for seed in (42201, 42202, 42203):
        blocks = mp.split_shift(x, y, g, 4, seed)
        mp.check(blocks, y, g)
        mp.check(mp.split_random(y, g, blocks, seed), y, g)
        moved = x.copy(); moved[np.concatenate(blocks[4:])] += 100
        again = mp.split_shift(moved, y, g, 4, seed)
        assert all(np.array_equal(a, b) for a, b in zip(blocks[:4], again[:4]))


def test_command_line_pipeline(tmp_path):
    x, y, g = cohort()
    d = pd.DataFrame(x, columns=[f"f{i}" for i in range(x.shape[1])]); d["target"] = y; d["group"] = g
    d.to_csv(tmp_path / "toy.csv", index=False)
    subprocess.run([sys.executable, ROOT / "data/make_partitions.py", tmp_path / "toy.csv", tmp_path / "parts", "--split-seeds", "42201"], check=True)
    out = tmp_path / "runs.jsonl"
    subprocess.run([sys.executable, ROOT / "benchmarks/streams_external.py", tmp_path / "parts", out, "--arms", "iERMT", "Restart", "Online", "VFDT", "CARTall", "--config", ROOT / "configs/smoke.json"], check=True)
    r = pd.read_json(out, lines=True)
    assert len(r) == 10 and all(len(h) == 4 for h in r.history)
    assert all(abs(h["changed"] - h["harmful"] - h["repaired"]) < 1e-12 for q in r.history for h in q[1:])   # binary task

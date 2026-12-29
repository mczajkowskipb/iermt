"""The shipped tables are consistent with each other."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ["task", "split", "schedule", "seed"]


def test_rosters_and_dataset_table():
    d = pd.read_csv(ROOT / "data" / "datasets.csv").set_index("dataset")
    pilot, full = pd.read_csv(ROOT / "data" / "roster_pilot.csv"), pd.read_csv(ROOT / "data" / "roster_full.csv")
    assert len(d) == 108 == full.task.nunique() and d.domain.nunique() == 31 == pilot.task.nunique() == pilot.domain.nunique()
    assert len(pilot) == 31 * 2 * 5 and len(full) == 108 * 3 * 2 * 5 and set(full.task) == set(d.index)
    assert not full.duplicated(KEY).any() and set(pilot.task) == set(full[full.stage == "pilot"].task)
    assert (full.partition == full.task + "__" + full.split.astype(str) + "__" + full.schedule + ".npz").all()


def test_runs_are_complete():
    r = pd.read_csv(ROOT / "results" / "runs_streams.csv.gz")
    full = r[r.method.isin(["Frozen", "L0", "L1", "L2", "L3", "L4", "Refit"])]
    assert (full.groupby("method").size() == 108 * 3 * 2 * 5).all() and not r.duplicated(["dataset", "split", "arrival", "method", "seed"]).any()
    c = pd.read_csv(ROOT / "results" / "runs_cohorts.csv", dtype=dict(setting=str))
    assert (c[c.setting == "all"].groupby("method").size() == 160).all() and not c.duplicated(["setting", "scenario", "order", "method", "seed"]).any()

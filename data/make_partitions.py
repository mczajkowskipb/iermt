#!/usr/bin/env python3
"""Turn one task table into the partitions of the article.

    python data/make_partitions.py TASK.csv OUT_DIR --blocks 4 --split-seeds 42201 42202 42203

TASK.csv: one row per sample, a column ``target`` (class), a column ``group`` (patient identifier) and
numeric feature columns. No other identifiers. Written for every split seed:

* TASK__SEED__PC1.npz  constructed shift. 25% of the patients of every class signature are held out as
  probes. The first principal axis is fitted on the training rows only (unlabelled); training and probe
  patients are cut into strata of this axis within each class signature. The three seeds visit the strata
  in ascending, descending and interior-first order.
* TASK__SEED__IID.npz  the same training and probe pools, dealt at random to the blocks.
* with --batch: TASK__SEED__A.npz  one 75/25 split (seeds 42101-42103 in the article).

Arrays: x (screened inputs of all blocks), y, g, lengths (rows per block; training blocks first, then the
same number of probe blocks), features. Imputation, filtering and the ANOVA screen use the first block only.
Tasks with too few patients per class are rejected, not repaired.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from iermt.screen import fit_screen


def signatures(y, g):
    out = {}
    for group in np.unique(g):
        out.setdefault(tuple(sorted(set(y[g == group].tolist()))), []).append(group)
    return out


def split_batch(y, g, seed):
    """75% training, 25% test patients within every class signature."""
    rng, train, test = np.random.default_rng(seed), [], []
    for _, groups in sorted(signatures(y, g).items()):
        a = np.array(sorted(groups)); rng.shuffle(a)
        n = 0 if len(a) == 1 else min(max(1, int(round(0.25 * len(a)))), len(a) - 1)
        test.extend(a[:n].tolist()); train.extend(a[n:].tolist())
    return [np.flatnonzero(np.isin(g, train)), np.flatnonzero(np.isin(g, test))]


def first_axis(train, everything, max_columns=1000):
    """Scores on the first principal axis of the standardised training rows (most variable columns)."""
    x = np.asarray(train, float)
    cols = np.flatnonzero(np.isfinite(x).any(0))
    x = np.where(np.isfinite(x[:, cols]), x[:, cols], np.nan)
    med = np.nanmedian(x, axis=0)
    x = np.where(np.isnan(x), med, x)
    var = x.var(0); keep = np.flatnonzero(var > 1e-12)
    if len(everything[0]) > max_columns:
        k = min(max_columns, len(keep))
        top = np.argpartition(-var[keep], k - 1)[:k]
        keep = keep[top[np.argsort(-var[keep][top], kind="stable")]]
    x, cols, med = x[:, keep], cols[keep], med[keep]
    if not len(cols):
        return np.zeros(len(everything))
    mean, sd = x.mean(0), x.std(0)
    z = (x - mean) / sd
    axis = np.linalg.svd(z, full_matrices=False)[2][0]
    if (z @ axis) @ z.mean(1) < 0:
        axis = -axis
    e = np.asarray(everything[:, cols], float)
    return (np.where(np.isfinite(e), e, med) - mean) / sd @ axis


def split_shift(x, y, g, blocks, seed, first_seed=42201):
    rng = np.random.default_rng(seed)
    sig = signatures(y, g)
    train, probe = {}, {}
    for s, groups in sorted(sig.items()):
        a = np.array(sorted(groups)); rng.shuffle(a); m = len(a)
        if m >= 4 * blocks:
            n = min(max(2 * blocks, int(round(0.25 * m))), m - 2 * blocks)
        else:
            n = min(max(1, int(round(0.25 * m))), m - 1) if m >= 2 else 0
        probe[s], train[s] = a[:n].tolist(), a[n:].tolist()
    pool = np.flatnonzero(np.isin(g, [q for v in train.values() for q in v]))
    score = first_axis(x[pool], x)
    mean = {q: float(score[g == q].mean()) for q in np.unique(g)}
    parts = []
    for source in (train, probe):
        strata = [[] for _ in range(blocks)]
        for i, s in enumerate(sorted(sig)):
            ordered = sorted(source[s], key=lambda q: (mean[q], str(q)))
            base, rest = divmod(len(ordered), blocks); at = 0
            for b in range(blocks):
                n = base + ((b - i) % blocks < rest)
                strata[b].extend(ordered[at:at + n]); at += n
        parts.append(strata)
    order = {4: ([0, 1, 2, 3], [3, 2, 1, 0], [1, 3, 0, 2]), 3: ([0, 1, 2], [2, 1, 0], [1, 2, 0])}[blocks][(seed - first_seed) % 3]
    return [np.flatnonzero(np.isin(g, part[b])) for part in parts for b in order]


def split_random(y, g, shift, seed):
    """Deal the patients of the same training and probe pools to the blocks at random."""
    rng, k, out = np.random.default_rng(seed + 95), len(shift) // 2, []
    for pool in (np.concatenate(shift[:k]), np.concatenate(shift[k:])):
        kinds, parts = {}, [[] for _ in range(k)]
        for q in np.unique(g[pool]):
            rows = pool[g[pool] == q]
            kinds.setdefault(tuple(np.unique(y[rows])), []).append(rows)
        for groups in kinds.values():
            rng.shuffle(groups)
            for j, rows in enumerate(groups):
                parts[j % k].extend(rows)
        out += [rng.permutation(v) for v in parts]
    return out


def check(blocks, y, g):
    seen = [set(g[b].tolist()) for b in blocks]
    if sum(map(len, seen)) != len(set(g.tolist())) or sorted(np.concatenate(blocks)) != list(range(len(y))):
        raise ValueError("patients or rows are lost or shared between blocks")
    support = min(len(set(g[b][y[b] == c].tolist())) for b in blocks for c in np.unique(y))
    if support < 2 and len(blocks) > 2:
        raise ValueError(f"only {support} patient(s) of a class in some block; use fewer blocks or drop the task")


def write(path, x, y, g, names, blocks):
    first = blocks[0]
    cols, med = fit_screen(x[first], y[first], 400, len(np.unique(y)))
    rows = np.concatenate(blocks); z = x[rows][:, cols]
    np.savez(path, x=np.where(np.isfinite(z), z, med), y=y[rows], g=np.unique(g, return_inverse=True)[1].ravel()[rows],
             lengths=[len(b) for b in blocks], features=np.asarray(names, str)[cols])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("table", type=Path); a.add_argument("output", type=Path)
    a.add_argument("--blocks", type=int, default=4, choices=(3, 4)); a.add_argument("--batch", action="store_true")
    a.add_argument("--split-seeds", type=int, nargs="+")
    o = a.parse_args()
    d = pd.read_csv(o.table)
    y = LabelEncoder().fit_transform(d.pop("target")); g = d.pop("group").astype(str).to_numpy(); x = d.to_numpy(float)
    o.output.mkdir(parents=True, exist_ok=True)
    for seed in o.split_seeds or ([42101, 42102, 42103] if o.batch else [42201, 42202, 42203]):
        if o.batch:
            sets = {"A": split_batch(y, g, seed)}
        else:
            shift = split_shift(x, y, g, o.blocks, seed)
            sets = {"PC1": shift, "IID": split_random(y, g, shift, seed)}
        for name, blocks in sets.items():
            check(blocks, y, g)
            write(o.output / f"{o.table.stem}__{seed}__{name}.npz", x, y, g, d.columns, blocks)
            print(o.table.stem, seed, name, [len(b) for b in blocks])

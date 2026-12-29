"""k-TSP against a slow, direct transcription of the algorithm of Tan et al. (2005). Synthetic data."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import cohorts_run  # noqa: E402
import ktsp_run  # noqa: E402
from ktsp import KS, KTSPTan  # noqa: E402
from test_experiments import job, make_scenario  # noqa: E402


def reference(x, y, m):
    p, ranks, scores = x.shape[1], rankdata(x, axis=1), []
    for i, j in itertools.permutations(range(p), 2):
        a, b = [(x[y == c, i] < x[y == c, j]).mean() for c in (0, 1)]
        gamma = abs((ranks[y == 1, i] - ranks[y == 1, j]).mean() - (ranks[y == 0, i] - ranks[y == 0, j]).mean())
        scores.append((-round(abs(b - a), 10), -round(gamma, 8), i, j, int(b >= a)))
    used, pairs = set(), []
    for _, _, i, j, c in sorted(scores):
        if i in used or j in used:
            continue
        pairs.append((i, j, c)); used |= {i, j}
        if len(pairs) == m:
            break
    return pairs


def vote(pairs, x, k):
    return np.array([int(2 * sum((c if r[i] < r[j] else 1 - c) for i, j, c in pairs[:k]) > k) for r in x])


@pytest.mark.parametrize("rep", range(12))
def test_equals_direct_transcription(rep):
    rng = np.random.default_rng(100 + rep)
    n, p = int(rng.integers(14, 26)), int(rng.integers(8, 22))
    x, y = rng.normal(size=(n, p)), rng.integers(0, 2, n)
    y[:4] = [0, 0, 1, 1]; x[y == 1, :3] += 1.2
    g = np.arange(n) // 2 if rep % 2 else np.arange(n)
    if rep % 3 == 0:
        x = np.round(x, 1)                                   # ties
    m = min(9, p // 2)
    f = KTSPTan().fit(x, y, g)
    assert [tuple(q) for q in f.P] == reference(x, y, m)
    ks = [k for k in KS if k <= m]
    errors = dict.fromkeys(ks, 0)
    for q in np.unique(g):
        t = g != q
        if len(np.unique(y[t])) < 2:
            for k in ks:
                errors[k] += (~t).sum()
            continue
        pairs = reference(x[t], y[t], m)
        for k in ks:
            errors[k] += (vote(pairs, x[~t], k) != y[~t]).sum()
    assert np.allclose([errors[k] / n for k in ks], f.err) and f.k == min(ks, key=lambda k: (errors[k], k))


@pytest.mark.parametrize("arm", ktsp_run.ARMS)
def test_runs_in_the_cohort_experiment(tmp_path, arm):
    name, cohorts = make_scenario(tmp_path)
    r = cohorts_run.run(job(tmp_path, name, cohorts, ("COH0", "COH1"), arm))
    assert len(r["history"]) == 2 and 0 <= r["history"][1]["seen_ba"] <= 1

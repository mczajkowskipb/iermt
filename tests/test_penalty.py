"""The experimental `tether` option: off by default (nothing changes), and when on it keeps more of the received tests. Synthetic data."""
import numpy as np
import pytest

from iermt import IERMTStream
from iermt import transfer as tr

KW = dict(alpha_size=0.01, population=16, max_generations=25, min_generations=5, patience=None, random_state=4331)


def block(n, seed, rule):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 16))
    noise = 0.15 * rng.normal(size=n)
    y = (x[:, 0] + noise > x[:, 1]).astype(int) if rule == "old" else (x[:, 2] + noise > x[:, 3]).astype(int)
    return x, y, np.arange(n)


def received_tests(est):
    return {int(p) for sn in est.learner_.deployed.nodes.values() for p in sn.preds}


def run(tether, seed=4331):
    factory = lambda: IERMTStream("pop_only", **{**KW, "random_state": seed}, learner_options=dict(tether=tether) if tether is not None else None)  # noqa: E731
    est = factory().partial_fit(*block(160, 1, "old"))
    received = received_tests(est)
    est, _ = tr.boundary(est, "tree", factory)             # only the L1 state crosses
    est.partial_fit(*block(160, 2, "new"))                  # the incoming patients follow a different relation
    return received, received_tests(est), est


def test_default_and_zero_tether_are_identical():
    _, _, a = run(None)
    _, _, b = run(0.0)
    x = block(60, 3, "new")[0]
    assert a.learner_.tether == 0.0 and b.learner_.tether == 0.0
    assert a.learner_.deployed.structure_signature() == b.learner_.deployed.structure_signature()
    assert np.array_equal(a.predict_proba(x), b.predict_proba(x))
    assert [i.structure_signature() for i in a.learner_.population] == [i.structure_signature() for i in b.learner_.population]


def test_negative_tether_rejected():
    with pytest.raises(ValueError, match="tether must be >= 0"):
        IERMTStream("pop_only", **KW, learner_options=dict(tether=-0.1)).partial_fit(*block(60, 1, "old"))


def test_tether_preserves_more_received_tests():
    received, free, _ = run(0.0)
    received_t, tethered, est = run(5.0)
    assert received == received_t and received
    kept_free, kept_tether = len(received & free) / len(received), len(received_t & tethered) / len(received_t)
    assert kept_tether > kept_free, (kept_free, kept_tether)
    assert est.learner_.tether == 5.0

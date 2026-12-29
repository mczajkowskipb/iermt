"""Digests recorded with the research code before the public release; exact on the pinned versions (Linux x86-64)."""
import hashlib
import numpy as np
import pytest
from iermt import IERMTStream

GOLDEN = {
    "cold": "eab41e745ecd83fb96a491c07589005922829d7b672f80984a05c9024f16e764",
    "cold_replay": "f56ac00a5a42f564eb345315ba04e24c8190352ca5db168cb91a6576ebb2c907",
    "persistent_replay": "c57821413aa0f6e69f19bb3e0b211f5ed2e623c08f1fbb81ab42e5780647db07",
}


@pytest.mark.parametrize("mode", GOLDEN)
def test_stream_digest(mode):
    x = np.random.default_rng(4330).normal(size=(210, 12))
    y = (x[:, 0] > x[:, 1]).astype(int)
    m = IERMTStream(mode, alpha_size=0.02, population=12, max_generations=5, patience=None, random_state=4331)
    h = hashlib.sha256()
    for block in np.split(np.arange(180), 3):
        m.partial_fit(x[block], y[block])
        core = m.learner_
        for a in (m.predict_proba(x[180:]), core.H, core.replay_ranks, core.replay_y):
            if a is not None:
                h.update(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes())
    assert h.hexdigest() == GOLDEN[mode]

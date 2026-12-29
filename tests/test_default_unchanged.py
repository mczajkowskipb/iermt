"""The four update modes reproduce the research code of the article bit for bit.

The digests were computed with the research code; they cover the pair table, the
predictions, the replay buffer, the counts of the deployed tree, the structure signatures of the whole population and the evaluation
counters after every block (exact on the pinned versions, Linux x86-64). The transfer options at their default values change nothing."""
import hashlib

import numpy as np
import pytest

from iermt import IERMTStream

KW = dict(alpha_size=0.02, population=12, max_generations=6, min_generations=1, patience=None, random_state=4331)
GOLDEN = {
    "cold": "fc3d6cf5b08d4ec5d305aa9a9e8835ab09073a3c91c3050377b53c4f8c012404",
    "cold_replay": "251502411318246036fc85b01a1bdcca86386fa9e84855ac60219520a3ff69d4",
    "persistent": "193b4cb03c28b6b35adb2ffc952ed933dda713a3899caeb9bc866d60fe919956",
    "persistent_replay": "67452cfc02d0dace0e519c3db8f3c4b184d2da2ee3aaaeb3b02b290f1a2cdd8a",
}
EXPLICIT_DEFAULTS = dict(carry_pairs=True, use_stamps=None, use_archive=None, leaf_decay=1.0, warm_max_steps=4, tether=0.0)


def digest(mode, learner_options=None):
    rng = np.random.default_rng(4330)
    x = rng.normal(size=(240, 14))
    y = (x[:, 0] + 0.3 * rng.normal(size=240) > x[:, 1]).astype(int)
    g = np.arange(240)
    m, h = IERMTStream(mode, **KW, learner_options=learner_options), hashlib.sha256()
    for idx in np.array_split(np.arange(240), 3):
        m.partial_fit(x[idx], y[idx], g[idx])
        core = m.learner_
        for a in (m.predict_proba(x[:60]), core.H, core.replay_ranks, core.replay_y, core.deployed.leaf_counts[0]):
            if a is not None:
                h.update(np.ascontiguousarray(a).astype(a.dtype.newbyteorder("<"), copy=False).tobytes())
        h.update(repr([i.structure_signature() for i in core.population]).encode())
        h.update(repr((core.last_step_ind_evals, core.total_distinct_evals, core.last_actual_gen, core.archive_uids)).encode())
    return h.hexdigest()


@pytest.mark.parametrize("mode", GOLDEN)
def test_modes_equal_the_research_code(mode):
    assert digest(mode) == GOLDEN[mode]


def test_explicit_default_options_change_nothing():
    assert digest("persistent_replay", EXPLICIT_DEFAULTS) == GOLDEN["persistent_replay"]

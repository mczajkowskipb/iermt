import pickle
import numpy as np
import pandas as pd
import pytest
from iermt import IERMTClassifier, IERMTStream
from iermt.metrics import balanced_accuracy, jaccard, transition

FAST = dict(population=10, max_generations=4, patience=None)


def data(n=60, p=10, classes=2, seed=42):
    x = np.random.default_rng(seed).normal(size=(n, p))
    return x, (x[:, 0] > x[:, 1]).astype(int) if classes == 2 else np.arange(n) % classes


def test_first_block_equals_batch_fit():
    x, y = data()
    batch = IERMTClassifier(**FAST).fit(x, y)
    for mode in ("cold", "cold_replay", "persistent", "persistent_replay"):
        stream = IERMTStream(mode, **FAST).partial_fit(x, y)
        assert stream.export_rules() == batch.export_rules()
        np.testing.assert_array_equal(stream.predict_proba(x), batch.predict_proba(x))


def test_invariance_to_increasing_maps_of_a_row():
    x, y = data()
    m = IERMTClassifier(**FAST).fit(x, y)
    scale = np.random.default_rng(1).uniform(0.5, 3, (len(x), 1))
    np.testing.assert_array_equal(m.predict(x), m.predict(np.exp(scale * x) + 7))


def test_replay_buffer_and_continuity():
    x, y = data(210, 8, 3)
    m = IERMTStream(**FAST)
    for k in range(3):
        m.partial_fit(x[70 * k:70 * k + 70], y[70 * k:70 * k + 70])
        assert len(m.learner_.replay_y) == 64
        assert m.learner_.replay_ranks.dtype == np.uint16
    assert 0 <= jaccard(m.relations(), m.relations()) <= 1


def test_prediction_does_not_change_the_model():
    x, y = data(140, 8, 2)
    m = IERMTStream(**FAST).partial_fit(x[:70], y[:70])
    before = pickle.dumps(m)
    m.predict(x[70:] * 1e6)
    assert pickle.dumps(m) == before


def test_groups_stay_in_one_fold(monkeypatch):
    from iermt.learner import IERMTLearner
    original, folds = IERMTLearner._evaluate_matched_exposure, []

    def spy(self, ind, x, y, fold_ids, *a, **k):
        folds.append(fold_ids.copy())
        return original(self, ind, x, y, fold_ids, *a, **k)
    monkeypatch.setattr(IERMTLearner, "_evaluate_matched_exposure", spy)
    x, _ = data(60, 8)
    g = np.arange(60) // 3
    IERMTClassifier(**FAST).fit(x, g % 2, g)
    assert all(len(set(f[g == i])) == 1 for f in folds for i in set(g))


def test_two_patients_are_left_out_in_turn():
    from iermt.api import _group_folds
    assert _group_folds(np.array([0, 1, 0, 1]), np.array([7, 7, 9, 9]), 1).tolist() == [0, 0, 1, 1]
    assert _group_folds(np.array([0, 1]), np.array([7, 9]), 1) is None


@pytest.mark.parametrize("seed", [None, 1.5, True, -1])
def test_seed_must_be_a_nonnegative_integer(seed):
    with pytest.raises(ValueError, match="random_state"):
        IERMTClassifier(random_state=seed, **FAST).fit(*data())


def test_schema_and_classes():
    x, y = data()
    m = IERMTStream(**FAST).partial_fit(pd.DataFrame(x, columns=list("abcdefghij")), y)
    with pytest.raises(ValueError, match="schema"):
        m.predict(pd.DataFrame(x, columns=list("jihgfedcba")))
    with pytest.raises(ValueError):
        m.partial_fit(pd.DataFrame(x, columns=list("abcdefghij")), y + 5)


def test_string_labels_missing_values_and_rules():
    x, y = data()
    x[3, 0] = np.nan
    names = np.array(["control", "case"])[y]
    m = IERMTClassifier(**FAST).fit(x, names)
    assert set(m.predict(x)) <= {"control", "case"}
    assert "sum(" in m.export_rules() or "predict" in m.export_rules()
    assert m.decision_path(x[:1])[0][0] == 0


def test_accounting():
    y, a, b = [0, 0, 1, 1], [0, 0, 0, 1], [0, 1, 1, 1]
    t = transition(y, a, b)
    assert t == dict(harmful=0.25, repaired=0.25, changed=0.5, net_repair=0.0, changed_rows=0.5)
    assert balanced_accuracy([0, 0, 1], [0, 0, 0]) == 0.5
    # one patient with three rows counts once
    assert balanced_accuracy([0, 0, 0, 0, 1], [1, 1, 1, 0, 1], [1, 1, 1, 2, 3]) == 0.75

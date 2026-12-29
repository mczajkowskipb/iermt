"""Update accounting used in the article."""
import numpy as np


def _weights(y, groups):
    """Each class has equal mass and, within a class, each patient has equal mass."""
    y, groups = np.asarray(y), np.asarray(groups)
    _, inverse, count = np.unique(np.c_[np.unique(groups, return_inverse=True)[1], np.unique(y, return_inverse=True)[1]],
                                  axis=0, return_inverse=True, return_counts=True)
    w = 1.0 / count[inverse.ravel()]
    for c in np.unique(y):
        w[y == c] /= w[y == c].sum()
    return w / len(np.unique(y))


def balanced_accuracy(y, predicted, groups=None):
    """Mean recall over the classes present, one vote per patient within a class."""
    y = np.asarray(y)
    w = _weights(y, np.arange(len(y)) if groups is None else groups)
    return float(w[y == np.asarray(predicted)].sum())


def transition(y, before, after, groups=None):
    """Masses of harmful changes, repairs, all changes and net repair between two consecutive models."""
    y, a, b = map(np.asarray, (y, before, after))
    w = _weights(y, np.arange(len(y)) if groups is None else groups)
    harm, repair = w[(a == y) & (b != y)].sum(), w[(a != y) & (b == y)].sum()
    return dict(harmful=float(harm), repaired=float(repair), changed=float(w[a != b].sum()), net_repair=float(repair - harm),
                changed_rows=float(np.mean(a != b)))


def jaccard(a, b):
    """Continuity of two sets of tested pairs or inputs."""
    return len(a & b) / len(a | b) if a | b else float("nan")

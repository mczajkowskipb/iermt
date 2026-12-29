"""Within-row rank compression and heap-indexed tree helpers."""
import numpy as np


def compress_rows_to_ranks_nb(x):
    a = np.full(x.shape, 65535, np.uint16)
    for i, row in enumerate(x):
        ok = np.isfinite(row)
        a[i, ok] = np.unique(row[ok], return_inverse=True)[1]
    return a


def decompress_ranks_to_float_nb(a):
    return np.where(a == 65535, np.nan, a.astype(float))


def _extract_subtree(nodes, i):
    if i in nodes:
        return (
            nodes[i],
            _extract_subtree(nodes, 2 * i + 1),
            _extract_subtree(nodes, 2 * i + 2),
        )


def _delete_subtree(nodes, i):
    if i in nodes:
        del nodes[i]
        for j in [2 * i + 1, 2 * i + 2]:
            _delete_subtree(nodes, j)


def _insert_subtree(nodes, i, s, d):
    if s and (i + 1).bit_length() <= d:
        nodes[i] = s[0].clone_fresh_structure()
        for j in (1, 2):
            _insert_subtree(nodes, 2 * i + j, s[j], d)


def tree_edit_distance(a, b):
    u = set(a) | set(b)
    d = sum(a.get(i) != b.get(i) for i in u)
    return d, d / max(1, len(u))

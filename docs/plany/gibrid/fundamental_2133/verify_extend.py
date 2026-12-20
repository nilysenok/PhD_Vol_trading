"""Independent stage-specific expansions of the 47 original path features."""

import numpy as np


_GROUP = np.array([0, 1, 2, 2, 3, 0, 0, 5, 1, 4, 3, 2, 1, 4, 5, 3, 5])


def _mean(values, allowed):
    return np.einsum("tj,ij->ti", values, allowed) / np.maximum(1, allowed.sum(axis=1))


def extend(b, x, stage, info):
    """Append baseline levels, personal slopes, peer shocks, then optional U."""
    b, x = np.asarray(b, float), np.asarray(x, float)
    if b.ndim != 2 or b.shape[1] != 17 or x.shape != (*b.shape, 47):
        raise ValueError("expected baseline (T,17) and features (T,17,47)")
    if stage not in (1, 2, 3) or info not in (0, 1):
        raise ValueError("invalid stage or information switch")
    if not (np.isfinite(b) & (b > 0)).all():
        raise ValueError("baseline must be finite and positive")
    identity = np.eye(17, dtype=bool)
    level = np.log(b / .0004)
    columns = [x[:, :, :45], level[:, :, None], _mean(level, ~identity)[:, :, None]]

    def personal(values):
        columns.append(values[:, :, None] * identity)

    if stage >= 2:
        for values in (level, x[:, :, 2], x[:, :, 3], x[:, :, 10]):
            personal(values)
    if stage >= 3:
        same = _GROUP[:, None] == _GROUP[None, :]
        shock = x[:, :, 7]
        inside = _mean(shock, same & ~identity)
        outside = _mean(shock, ~same)
        personal(inside)
        personal(outside)
        personal(inside * (x[:, :, 1] - x[:, :, 4]))
    if info:
        columns.append(x[:, :, 45:47])
    return np.concatenate(columns, axis=2)


def _check():
    rng = np.random.default_rng(2133)
    b = rng.lognormal(-8, 1, (4, 17))
    x = rng.normal(size=(4, 17, 47))
    x[:, :, 11:28] = np.eye(17)
    x[:, :, 28:45] = x[:, :, 1, None] * np.eye(17)
    groups = ((0, 5, 6), (1, 8, 12), (2, 3, 11), (4, 10, 15), (9, 13), (7, 14, 16))
    for stage, width in enumerate((47, 115, 166), start=1):
        for info in (0, 1):
            output = extend(b, x, stage, info)
            assert output.shape == (4, 17, width + 2 * info)
            for t, i in np.ndindex(b.shape):
                group = next(names for names in groups if i in names)
                peers = [j for j in group if j != i]
                other = [j for j in range(17) if j not in group]
                inside = np.mean(x[t, peers, 7]) if peers else 0.
                outside = np.mean(x[t, other, 7])
                ln = np.log(b[t]) - np.log(.0004)
                row = [*x[t, i, :45], ln[i], np.delete(ln, i).mean()]
                values = [ln[i], *x[t, i, [2, 3, 10]], inside, outside,
                          inside * (x[t, i, 1] - x[t, i, 4])]
                for value in values[:(width-47)//17]:
                    block = [0.] * 17
                    block[i] = value
                    row.extend(block)
                if info:
                    row.extend(x[t, i, 45:])
                np.testing.assert_allclose(output[t, i], row, rtol=1e-14, atol=1e-14)
    print("PASS six widths, every personal slope, six groups and own-name exclusion")


if __name__ == "__main__":
    _check()

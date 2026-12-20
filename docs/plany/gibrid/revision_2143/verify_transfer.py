"""Independent path for 2144–2146. The command-line checks use synthetic data only."""
import numpy as np
from ..fundamental_2133 import verify_extend, verify_fit

CODES = (2144, 2145, 2146)
ANCHORS = (0, 4, 21)


def weights(y, v, num):
    """Sort settlements within a name. Each run of equal dates is one fact."""
    y = np.asarray(y, dtype=float)
    dates = np.asarray(v, dtype='datetime64[D]')
    if num not in CODES or y.ndim != 3 or y.shape[1:] != (17, 22) or dates.shape != y.shape:
        raise ValueError('expected a transfer code and matching T by 17 by 22 arrays')
    valid = y > 0
    if np.isnat(dates[valid]).any() or not np.isfinite(y[valid]).all():
        raise ValueError('each positive label needs a finite value and a settlement date')
    out = np.zeros(y.shape)
    facts = 0
    for i in range(17):
        t, h = np.nonzero(valid[:, i])
        if not len(t):
            continue
        stamps = dates[t, i, h]
        order = np.argsort(stamps)
        seq = stamps[order]
        edges = np.flatnonzero(np.r_[True, seq[:-1] != seq[1:], True])
        facts += len(edges)-1
        if num == 2145:
            lengths = np.diff(edges)
            share = np.repeat(1. / lengths, lengths)
            out[t[order], i, h[order]] = share
            np.testing.assert_allclose(np.add.reduceat(share, edges[:-1]), 1., atol=1e-14, rtol=0.)
    if num == 2145:
        np.testing.assert_allclose(out.sum(), facts, atol=1e-13, rtol=1e-13)
        return out
    # In 2144 N includes facts seen only on a discarded horizon.
    per_name = facts / (17 * (22 if num == 2144 else 3))
    for h in (ANCHORS if num == 2144 else range(22)):
        rows, names = np.nonzero(valid[:, :, h])
        counts = np.bincount(names, minlength=17)
        out[rows, names, h] = per_name / counts[names]
    return out


def predict(train, test):
    """Return all three anchored forecasts and their full linked coefficient paths."""
    b, x, y, v = train
    current, features = test
    design = verify_extend.extend(b, x, 1, 0)
    query = verify_extend.extend(current, features, 1, 0)
    if np.shape(y) != (*design.shape[:2], 22):
        raise ValueError('training labels and features have different shapes')
    ratio = np.where(y > 0, y, 0.) / b[:, :, None]
    estimates = []
    for num in CODES:
        mass = weights(y, v, num)
        beta = verify_fit.fit(design.reshape(-1, 47), ratio.reshape(-1, 22), mass.reshape(-1, 22), arm=4)
        estimates.append(beta)
    coef = np.stack(estimates)
    log_change = np.einsum('tip,nhp->ntih', query, coef[:, ANCHORS, :])
    issued = np.exp(log_change) * current[None, :, :, None]
    if not (np.isfinite(issued).all() and (issued > 0).all() and np.isfinite(coef).all()):
        raise ArithmeticError('invalid linked solution')
    return issued, coef


def _sparse():
    y = np.zeros((4, 17, 22))
    v = np.full(y.shape, np.datetime64('NaT', 'D'))
    # Two names share a calendar date. One fact appears only at a discarded h.
    entries = [(0, 0, 0, 1), (2, 0, 0, 3), (1, 0, 1, 3), (0, 0, 2, 3),
               (2, 1, 0, 3), (0, 2, 4, 5), (0, 3, 21, 22), (0, 4, 1, 2)]
    for t, i, h, k in entries:
        y[t, i, h] = 1.
        v[t, i, h] = np.datetime64('2000-01-01') + k
    v[3, 0, 0] = v[0, 0, 0]
    for num in CODES:
        expected = np.zeros_like(y)
        c = 6 / (17 * (22 if num == 2144 else 3))
        targets = {2144: [c/2, c/2, 0, 0, c, c, c, 0],
                   2145: [1, 1/3, 1/3, 1/3, 1, 1, 1, 1],
                   2146: [c/2, c/2, c, c, c, c, c, c]}[num]
        for (t, i, h, _), value in zip(entries, targets):
            expected[t, i, h] = value
        np.testing.assert_array_equal(weights(y, v, num), expected)
        np.testing.assert_array_equal(weights(y*0, v, num), y*0)
        np.testing.assert_array_equal(weights(y[::-1], v[::-1], num), expected[::-1])
    invalid = v.copy()
    invalid[1, 0, 1] = np.datetime64('NaT')
    try:
        weights(y, invalid, 2144)
    except ValueError:
        return
    raise AssertionError('missing settlement date accepted')


def _synthetic():
    rng = np.random.default_rng(2145)
    b = rng.lognormal(-8., .45, (18, 17))
    x = rng.normal(0., .3, (*b.shape, 47))
    x[:, :, 0] = 1.
    x[:, :, 11:28] = np.eye(17)
    x[:, :, 28:45] = x[:, :, 1, None] * np.eye(17)
    test = b[-2:], x[-2:]
    b, x = b[:-2], x[:-2]
    t, i, h = np.indices((*b.shape, 22))
    k = t+h+1
    v = np.datetime64('2000-01-01') + k
    y = rng.lognormal(-8., .7, (17, 38))[i, k]
    y[(i+k) % 17 == 0] = 0.
    v[k >= 31] = np.datetime64('NaT')
    y[np.isnat(v)] = 0.
    group = {}
    for idx in zip(*np.where(y > 0)):
        group.setdefault((idx[1], v[idx]), []).append(idx)
    total = len(group)
    each = np.zeros_like(y)
    for members in group.values():
        for idx in members:
            each[idx] = 1. / len(members)
    np.testing.assert_array_equal(weights(y, v, 2145), each)
    np.testing.assert_allclose([weights(y, v, n).sum() for n in CODES], [total*3/22, total, total*22/3])
    start, beta = predict((b, x, y, v), test)
    assert start.shape == (3, 2, 17, 3) and beta.shape == (3, 22, 47)
    for j in range(3):
        q = verify_extend.extend(*test, 1, 0)
        for pos, horizon in enumerate(ANCHORS):
            direct = test[0] * np.exp(np.dot(q, beta[j, horizon]))
            np.testing.assert_allclose(start[j, :, :, pos], direct, atol=0., rtol=1e-12)
    for col, expected in ((2, [False, True, True]), (4, [True, True, True])):
        moved = y.copy()
        moved[:, :, col] *= 2.
        other, coef = predict((b, x, moved, v), test)
        for j, changed in enumerate(expected):
            if changed:
                assert np.max(abs(other[j]/start[j]-1.)) > 1e-6
                assert np.max(abs(coef[j]-beta[j])) > 1e-6
            else:
                np.testing.assert_array_equal(start[j], other[j])
                np.testing.assert_array_equal(beta[j], coef[j])
    cold, zero = predict((b[:0], x[:0], y[:0], v[:0]), test)
    np.testing.assert_array_equal(cold, np.broadcast_to(test[0][None, :, :, None], cold.shape))
    assert np.all(zero == 0.)
    print('PASS 2144–2146, sparse support, date order, equal facts, cold start, label sensitivity')
    print('Synthetic fact count', total, '2145 anchor shares', each.sum((0, 1))[list(ANCHORS)]/total)


if __name__ == '__main__':
    assert __debug__
    _sparse()
    _synthetic()

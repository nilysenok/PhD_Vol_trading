"""Cross-check two independent algorithms on generated H1 grids without any input adapter."""
import unittest
from itertools import product

import numpy as np
import author70
import peer70


def compare(a, b, label):
    if set(a) != set(b):
        raise AssertionError((label, set(a), set(b)))
    for k in a:
        i = np.argwhere(np.asarray(a[k]) != np.asarray(b[k]))
        if i.size:
            loc = tuple(i[0])
            raise AssertionError((label, k, len(i), loc, a[k][loc], b[k][loc]))


def synth(seed, size=9 * 96):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, .02, size)))
    o = c * np.exp(rng.normal(0, .004, size))
    h, l = np.maximum(c, o) * 1.001, np.minimum(c, o) * .999
    end = np.arange(size) % 9 == 8
    if seed % 2:
        mask = rng.random(size) < .02
        for field in (o, h, l, c):
            field[mask] = np.nan
    k = np.zeros(size, bool)
    last, channel = [], False
    for i in range(size):
        if i:
            k[i] = k[i - 1]
        if np.isnan(c[i]):
            continue
        if len(last) >= 50:
            if c[i] > h[last[-50:]].max():
                channel = True
            if c[i] < l[last[-50:]].min():
                channel = False
        if end[i] or channel:
            k[i] = channel
        last.append(i)
    return o, h, l, c, k, end


class Comparison(unittest.TestCase):
    def test_signals_and_prefix(self):
        for seed in range(10):
            data = synth(seed)
            a = author70.signals(*data)
            compare(a, peer70.signals(*data), seed)
            for n in (377, 477):
                compare({k: v[:n] for k, v in a.items()},
                        peer70.signals(*(v[:n] for v in data)), (seed, n))

    def test_ledger(self):
        rng = np.random.default_rng(20261220)
        month = np.arange(9 * 28) // (9 * 4)
        shape = (len(month), 7)
        o = rng.uniform(10, 100, shape)
        o[rng.random(shape) < .13] = np.nan
        state = (rng.random(shape) < .19).cumsum(axis=0) % 2 == 1
        for i in range(1, len(o)):
            miss = np.isnan(o[i])
            state[i, miss] = state[i-1, miss]
        right = rng.random((7, 7)).argsort(axis=1)[month] < 3
        right[month == 0] = False
        for args in product((1, 2), (1, 2), (False, True)):
            a = author70.execute(o, state, right, month, *args)
            b = peer70.execute(o, state, right, month, *args)
            compare(a, b, args)
            np.testing.assert_array_equal(a['held'], np.cumsum(a['fills'], axis=0))
            self.assertLessEqual(a['held'].sum(axis=1).max(), 3)
            self.assertFalse(a['held'][month == 0].any())
            self.assertFalse(a['fills'][np.isnan(o)].any())
            self.assertFalse(((a['fills'] > 0) & ~right).any())


if __name__ == '__main__':
    unittest.main()

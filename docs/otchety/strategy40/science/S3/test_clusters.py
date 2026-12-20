"""Small synthetic checks. Exhaustive certificate is a separate clusters.py run."""

from fractions import Fraction
from math import comb
import unittest

import numpy as np

import clusters as cc


class TestBounds(unittest.TestCase):
    def test_limit_is_conservative(self):
        # A(309/10**6) < 80% by integer arithmetic.
        a, b = 309, 10**6
        ways = sum(comb(10000, j)*a**j*(b-a)**(10000-j) for j in range(5))
        self.assertTrue(5*ways < 4*b**10000)
        for m, k in [(48, 14), (36, 13)]:
            self.assertGreater(cc.tail_floor(m, k), Fraction(a, b))
            self.assertLess(cc.tail_floor(m, k+1), Fraction(a, b))
        combined = 1 - (1-cc.tail_floor(48, 12))*(1-cc.tail_floor(36, 12))
        a, b = 1696, 10**6
        self.assertGreater(combined, Fraction(a, b))
        ways = sum(comb(10000, j)*a**j*(b-a)**(10000-j) for j in range(5))
        self.assertTrue(100000*ways < 19*b**10000)

    def test_tail_vs_two_point_exact(self):
        for m in (48, 36):
            d = m//3
            for k in range(m-1):
                n = m-k
                for neg in range(1, n):
                    # n-neg positive outcomes at +neg, neg outcomes at -(n-neg).
                    # The residual mean is zero, a tie is a failure.
                    ways = sum(comb(d, j)*neg**j*(n-neg)**(d-j) for j in range(d+1)
                               if d*neg <= j*n)
                    self.assertLessEqual(cc.tail_floor(m, k), Fraction(ways, m**d))

    def test_moderate_vs_direct_sums(self):
        # Independent recursion for the upper bounds with ties, zeros and exclusions.
        m = 36
        hist = {0: 1}
        for _ in range(m//3):
            new = {}
            for s, w in hist.items():
                for x, count in [(2, 15), (-1, 8), (0, 10)]:
                    new[s+x] = new.get(s+x, 0) + w*count
            hist = new
        ways = sum(w for s, w in hist.items() if s <= 0)
        self.assertEqual(cc.loss_floor(m, 3, 15, 8, 2, 1), Fraction(ways, m**12))
        self.assertGreater(hist[0], 0)
        self.assertEqual(cc.loss_floor(36, 0, 0, 0, 2, 1), 1)
        self.assertEqual(cc.loss_floor(48, 3, 40, 0, 2, 1), Fraction(5, 48)**16)
        self.assertEqual(cc.loss_floor(48, 0, 48, 0, 2, 1), 0)

    def test_amplitudes(self):
        limit = Fraction(309, 10**6)
        for m, minimum in [(48, 22), (36, 19)]:
            self.assertEqual(cc.required(m, 3, m//4, 5, 1, limit), minimum)
            self.assertGreater(cc.loss_floor(m, 3, minimum-1, m//4, 5, 1), limit)
            self.assertIsNone(cc.required(m, 3, m//4, 1, 1, limit))

    def test_month_omission_is_not_a_certificate(self):
        for m in (36, 48):
            xs = [42] + [-20, -20, 41]*(m//3-1) + [-20, -20]
            self.assertLess(sum(xs)-max(xs), 0)
            self.assertEqual(len(xs), m)
            blocks = [sum((xs+xs)[j:j+3]) for j in range(m)]
            self.assertGreater(min(blocks), 0)
            self.assertGreater(cc.calendar_ceiling([None]+xs[1:]), 0)

    def test_calendar_ceiling(self):
        for m in (48, 36):
            xs = [None] + [1]*(m//2) + [-2]*(m//2-1)
            self.assertLess(cc.calendar_ceiling(xs), 0)
            self.assertEqual(cc.calendar_ceiling([0]*m, 0), 0)
            self.assertGreater(cc.calendar_ceiling([0]*m), 0)
            self.assertEqual(cc.calendar_ceiling([2]*m, 0), (m-3)*6)
            with self.assertRaises(ValueError):
                cc.calendar_ceiling([None]*6+[0]*(m-6))
            with self.assertRaises(ValueError):
                cc.calendar_ceiling([0.1]*m)

    def test_invalid(self):
        for args in [(48, 3, 35, 11, 3, 1), (12, 0, 3, 3, 1, 1), (36, 0, 2, 3, 0, 1)]:
            with self.assertRaises(ValueError):
                cc.loss_floor(*args)


class TestCertificate(unittest.TestCase):
    def test_residual_and_signs(self):
        c = np.eye(4, dtype=np.int64)
        self.assertTrue(cc.balanced(c, 1))
        self.assertFalse(cc.balanced(c[[0, 0, 1, 2]], 1))
        x = np.array([[3, 0], [2, 1]], dtype=np.int64)
        self.assertFalse(cc.balanced(x, 3))  # every row puts more mass on the first
        self.assertFalse(cc.certificate(c, c, 2*c, 1, 1))
        self.assertFalse(cc.certificate(c, c, (2**37+1)*c, 1, 1))
        with self.assertRaises(ValueError):
            cc.balanced(c, 3)

    def test_all_calendar_shapes(self):
        for m in (48, 36):
            covered = set(cc.excluded(m))
            # Adjacent excluded arcs already count as a single interval.
            self.assertEqual(len(covered), comb(m, 3) + 4*m + m*(m-7)//2 + m*(m-8))
            for r in range(1, 6):
                for i in range(m):
                    for j in (range(m) if r <= 2 else [i]):
                        months = {(i+h) % m for h in range(r)} | {j}
                        holes = {(v-u) % m for v in months for u in range(3)}
                        self.assertIn(tuple(sorted(holes)), covered)

    def test_grid_shapes(self):
        for m, c in zip((48, 36), cc.grids()):
            self.assertEqual(c.shape, (10000, m))
            self.assertTrue(np.all(c.sum(axis=1) == m//3))
            self.assertTrue(np.any(c > 1))


if __name__ == '__main__':
    unittest.main()

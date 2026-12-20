"""Вымышленные границы и исполненные группы. Цены рынка и история не нужны."""
from fractions import Fraction as F
from itertools import product
import unittest

from test_s507_witness import Levels, decide


class Groups(unittest.TestCase):
    def test_pivot(self):
        trials = [(94, 99.75, 98, 99.5, 1, 0), (94, 99.75, 99.5, 100, 0, 1),
                  (94, 99.75, 99.25, 99.75, 1, 0), (94, 99.75, 98, 100, 1, 1),
                  (94, 99.75, 98, 99.25, 0, 0), (95.5, 99, 98, 99.5, 0, 1),
                  (96, 99, 98, 99.5, 0, 1)]
        for low, p, a, b, br, b2 in trials:
            t = F(104 + low + p) / 3
            # Незадействованные недельный и месячный признаки здесь фиксированы.
            levels = Levels(100, p, 101, 104, 99, 105, 104, t, 105, 5, 20)
            decisions, _ = decide(levels, [a, b, b, 103, 103, 103])
            self.assertEqual((decisions["BR"], decisions["B2"]), (br, b2))

    def test_nesting(self):
        for u, t, m in product([99, 101], [98, 99, 100, 101, 102], [98, 100, 102]):
            h = Levels(u, 99, 103, 100, t, m, 100, 99, 103, 5, 20)
            for c in product([98, 99, 100, 101, 102], repeat=6):
                d, _ = decide(h, c)
                for center, control in [("A", "AJ"), ("B", "BY"), ("C", "Q")]:
                    self.assertLessEqual(d[center], d[control])

    def test_retained_loss(self):
        gross = [9, 7, 6, 2]
        net = [y - 10 for y in gross]
        kept, dropped = sum(net[:2]), sum(net[2:])
        self.assertEqual((kept, kept - sum(net), (kept - dropped) / 2), (-4, 12, 4))
        self.assertEqual(sum(gross[:2])-sum(gross), -8)
        self.assertEqual(F(20, kept - sum(net)), F(5, 3))

    def test_effect_of_size_and_money(self):
        self.assertEqual(5 - (2 * 5 - 3), -2)
        self.assertEqual(1 - (6 - 3), -2)
        def charge(a, b):
            return max(10 * a, a + 7 * b)
        self.assertEqual(charge(1, 1) - charge(1, 0), 0)
        self.assertEqual(charge(1, 1) - charge(0, 1), 3)
        self.assertNotEqual(charge(1, 1), charge(0, 1) + charge(1, 0))

    def test_cell_deletions(self):
        # Одна потеря целой ячейки и потеря только части строк различны.
        raw = [(2, 4, 1), (3, 5, -2), (1, 3, 7)]
        def totals(rows):
            return (sum(min(a, b) for a, b, _ in rows),
                    sum(min(a, b) * v for a, b, v in rows))
        self.assertEqual(totals(raw), (6, 3))
        deleted = [totals(raw[:i]+raw[i+1:]) for i in range(len(raw))]
        self.assertEqual(deleted, [(4, 1), (3, 9), (5, -4)])
        self.assertEqual(tuple(map(sum, zip(*deleted))), (12, 6))
        self.assertEqual(totals([(2, 1, 1), *raw[1:]]), (5, 2))


if __name__ == "__main__":
    unittest.main()

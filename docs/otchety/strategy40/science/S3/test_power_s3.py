"""Model checks. Only synthetic masks and constant inputs."""

import unittest
from itertools import combinations, product
from math import ceil, comb, sqrt

import numpy as np

import power_s3 as p
import seed_support as masks


class Power(unittest.TestCase):
    def test_exact_binomial_probability(self):
        for q in (0., .0001, .0004, .0005, .001):
            expected = sum(comb(10000, i) * q**i * (1-q)**(10000-i) for i in range(5))
            self.assertAlmostEqual(expected, p.pass_chance(q), 11)
        self.assertAlmostEqual(p.pass_chance(.0004), .62883694, 8)
        self.assertAlmostEqual(p.pass_chance(.0005), .44044941, 8)

    def test_confidence(self):
        self.assertAlmostEqual(p.clopper(0)[2], 1 - .05 ** (1 / p.B))
        self.assertLess(p.clopper(1)[2], .0005)
        self.assertGreater(p.clopper(2)[2], .0005)
        low, high, upper = p.clopper(4)
        # The lower endpoint inverts P(K >= 4), the upper one P(K <= 4).
        self.assertAlmostEqual(p.binom.cdf(3, p.B, low), .975)
        self.assertAlmostEqual(p.pass_chance(high), .025)
        self.assertAlmostEqual(p.pass_chance(upper), .05)

    def test_symmetry(self):
        for u in (.50, .80, .95):
            q = p.mass(u)
            h = p.balanced(q)
            self.assertAlmostEqual(p.joint(h, h), q, 15)
            self.assertAlmostEqual(p.pass_chance(q), u)
        self.assertAlmostEqual(p.joint(.04, .0656), .102976)

    def test_all_bad_blocks(self):
        for n in (48, 36):
            for q in (.0004, p.mass(.95), p.balanced(p.mass(.95))):
                k = p.required_positive(n, q)
                self.assertGreater(p.floor_mass(n, k-1), q)
                self.assertLessEqual(p.floor_mass(n, k), q)
        self.assertEqual([p.required_positive(n, p.mass(.95)) for n in (48, 36)], [20, 19])
        q = p.joint(p.floor_mass(48, 18), p.floor_mass(36, 18))
        self.assertAlmostEqual(p.pass_chance(q), .10777299, 8)

    def test_payoff_lattice(self):
        # Exhaustive reference on three triplets, including zero sums.
        for wins, ratio in product(range(4), (1, 2, 4)):
            calendar = [(ratio if i // 3 < wins else -1) if i % 3 == 0 else 0
                        for i in range(9)]
            blocks = [sum(calendar[(j+t) % 9] for t in range(3)) for j in range(9)]
            failures = sum(sum(x) <= 0 for x in product(blocks, repeat=3))
            self.assertAlmostEqual(failures / 9**3, p.model_one(3, wins, ratio))

    def test_power(self):
        for ratio in (1, 2, 3, 5, 10):
            self.assertEqual(p.model_power(0, ratio), 0)
            self.assertEqual(p.model_power(1, ratio), 1)
            for target in (.80, .95):
                self.assertAlmostEqual(p.model_power(p.required_theta(target, ratio), ratio),
                                       target, 11)
        self.assertAlmostEqual(p.model_power(.8, 2), .40694714, 8)

    def test_normal_bound(self):
        z, t, size = p.normal_design()
        self.assertAlmostEqual(p.pass_chance(p.joint(p.ND.cdf(-z), p.ND.cdf(-z))), .95)
        self.assertAlmostEqual(.95 * p.ND.cdf(t)**2, .8)
        self.assertEqual(ceil((size/.5)**2), 105)
        self.assertAlmostEqual(size/sqrt(12), 1.47579, 5)

    def test_dsr(self):
        self.assertAlmostEqual(p.dsr_penalty(3584), 3.60199132, 8)
        self.assertGreater(p.dsr_penalty(3590), p.dsr_penalty(3584))
        self.assertGreater(p.dsr_penalty(3704), p.dsr_penalty(3590))


class SyntheticSupport(unittest.TestCase):
    def test_handmade_circular_masks(self):
        grid = np.array([[0, 3], [4, 5], [1, 1], [1, 2], [5, 5]])
        miss = masks.masks(grid, 6)
        for width in range(1, 7):
            def missed(group):
                return sum(not group.intersection({(b+k) % 6 for b in row for k in range(3)})
                           for row in grid)
            exact = min(missed(set(subset)) for subset in combinations(range(6), width))
            self.assertEqual(masks.minimum_misses(miss, width, len(grid)), exact)
            arcs = []
            for count in (1, 2):
                arcs.append(min(missed({(a+i) % 6 for i in range(x)} |
                                        {(b+i) % 6 for i in range(width-x)})
                                for a, b in product(range(6), repeat=2)
                                for x in ([width] if count == 1 else range(width+1))))
            tables = masks.concentrated(miss, len(grid))
            self.assertEqual([t[width] for t in tables], arcs)

    def test_bad_mask(self):
        with self.assertRaises(ValueError):
            masks.minimum_misses([16], 1, 4)
        self.assertEqual(masks.bounded_count(15, 2), 2)
        self.assertEqual(masks.bounded_count(15, 6), 4)

    def test_fixed_seed(self):
        actual = []
        for n, support, one, two in masks.support():
            spans = [min(s for s, m in t.items() if m <= 4) for t in (one, two)]
            actual.append((n, support, spans, one[12]))
        self.assertEqual(actual, [(48, {4: 58, 5: 5}, [16, 12], 32),
                                  (36, {4: 44, 5: 3}, [15, 11], 18)])


if __name__ == '__main__':
    unittest.main()

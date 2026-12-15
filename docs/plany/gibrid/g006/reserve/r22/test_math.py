import unittest
from fractions import Fraction as F
import math
import mpmath as mp
from real import (real, log, sqrt, mean, g, evaluate, rn64, solve,
                  certify_equations, NumericalStop, PRECISIONS, rn_interval)
from projection import certify, geometry, matrix, balances
from model import phi, fit_coarse, coarse_mu, personal_scores, market_scores
from protocol import qlike, lottery


def prices():
    b = [float(1+i/3) for i in range(17)]
    x = [float(1.3+i/2+(i % 3)/7) for i in range(17)]
    m = [float(0.9+i*i/13) for i in range(17)]
    z = [F((i*i+3*i) % 17, 17) for i in range(17)]
    return b, x, m, z


class RealTests(unittest.TestCase):
    def test_exact_binary64(self):
        self.assertEqual(real(0.1).rational, F.from_float(0.1))

    def test_half_even(self):
        a = F(1)+F(1, 2**53)
        self.assertEqual(rn64(a)[0], 1.0)
        self.assertEqual(rn64(a+F(1, 2**110))[0], math.nextafter(1., 2.))

    def test_log_relation_not_rounded_quotient(self):
        a, b = 1.1, 1.7
        mp.iv.dps = 96
        x = evaluate(log(real(a)/real(b)))
        with mp.workdps(110):
            exact = mp.log(mp.mpf(a)/mp.mpf(b))
            self.assertTrue(mp.mpf(x.a) <= exact <= mp.mpf(x.b))

    def test_rational_sqrt_and_structural_zero(self):
        self.assertEqual(sqrt(F(4, 9)).rational, F(2, 3))
        v = log(real(3)/7)
        self.assertEqual(v-v, real(0))
        self.assertEqual(log(1), real(0))

    def test_interval_log_rn(self):
        rounded, proof = rn64(log(2))
        self.assertEqual(rounded, math.log(2))
        self.assertIn(proof['digits'], PRECISIONS)

    def test_exact_endpoint_conversion(self):
        mp.iv.dps = 96
        interval = evaluate(real(F(1, 4))+log(2)-log(2))
        self.assertEqual(rn_interval(interval), .25)
        around = mp.iv.mpf([evaluate(real(1)+F(1, 2**53)-F(1, 2**300)).a,
                            evaluate(real(1)+F(1, 2**53)+F(1, 2**300)).b])
        with self.assertRaises(NumericalStop):
            rn_interval(around)

    def test_equations(self):
        A, y = [[3, 1], [1, 2]], [5, 5]
        x = solve(A, y)
        self.assertEqual([a.rational for a in x], [F(1), F(2)])
        certify_equations(A, x, y)
        with self.assertRaises(NumericalStop):
            certify_equations(A, [1, 1], y)

    def test_g_bounds(self):
        for x in [-10**9, -1, 0, 1, 10**9]:
            self.assertLess(abs(g(x).rational), 1)

    def test_fit_cold(self):
        fit = fit_coarse([])
        self.assertEqual(coarse_mu(1.25, phi(1.25, 2., []), fit)[0], 1.25)

    def test_fit_constant(self):
        rows = [{'target': i, 'phi': phi(1., 1., []), 'q': 2.} for i in range(22)]
        fit = fit_coarse(rows)
        self.assertTrue(fit['ready'])
        self.assertEqual(coarse_mu(1., phi(1., 1., []), fit)[0], 2.)
        self.assertEqual([x.rational for x in fit['beta']], [F(0)]*6)
        certify_equations(fit['matrix'], fit['beta'], fit['rhs'])

    def test_fit_nonconstant_real_inputs(self):
        rows = [{'target': i, 'phi': phi(1.+i/32, 1.5+i/64, [F(i-5, 7)]*22),
                 'q': F(1)+F(i, 100)} for i in range(22)]
        fit = fit_coarse(rows)
        certify_equations(fit['matrix'], fit['beta'], fit['rhs'])
        value, proof = coarse_mu(2., phi(2., 2.5, [F(1, 5)]*22), fit)
        self.assertTrue(math.isfinite(value) and value >= 0)
        self.assertIn(proof['digits'], PRECISIONS)

    def test_zero_and_constant_U(self):
        for value in [0, 5]:
            p = personal_scores([value]*22)
            self.assertEqual(p['U_value'].rational, F(10, 21))
            self.assertEqual(p['U'], p['UP'])

    def test_U_bounds(self):
        for e in [list(range(22)), [(-1)**i for i in range(22)], [0]*21+[10]]:
            u = personal_scores(e)['U_value'].rational
            self.assertTrue(0 <= u <= 1)

    def test_market_bound(self):
        b, x, _, _ = prices()
        signals = [{'ready': True, 'S': real(F(i-8, 9)), 'M': real(F(1, 2)),
                    'F': real(F(2, 3))} for i in range(17)]
        fits = [{k: {'ready': True, 'center': real(F(-1, 2)), 'beta': real(i+1)}
                 for k in ('S', 'M', 'F')} for i in range(17)]
        out = market_scores(b, x, signals, fits)
        for rule in ('S', 'SM', 'SF', 'SG'):
            self.assertTrue(all(0 <= v.rational <= 1 for v in out[rule]))

    def test_lottery_not_average_price(self):
        z, _ = rn64(lottery(1., 4., 2., F(1, 2)))
        mixed, _ = rn64(qlike(2., 2.5))
        self.assertNotEqual(z, mixed)
        self.assertIsNone(lottery(1., 4., 0., F(1, 2)))


class ProjectionTests(unittest.TestCase):
    def test_global_full_rank_and_rounding(self):
        b, x, m, z = prices()
        result = certify(b, x, m, z)
        self.assertEqual(result['rank'], 5)
        self.assertTrue(all(0 <= p <= 1 for p in result['pi']+result['pi_N']))
        self.assertEqual(len(result['saved_balance']), 5)
        self.assertEqual(len(result['saved_N_balance']), 5)

    def test_exact_mu_dependency(self):
        b, x, _, z = prices()
        result = certify(b, x, [2.]*17, z)
        self.assertLessEqual(result['rank'], 4)
        self.assertTrue(any('common exact mu' in text for _, text in result['rank_proofs']))

    def test_exact_nonconstant_mu_dependency(self):
        b = [1.]*17
        x = [float(1+2**(i % 6)) for i in range(17)]
        m = [float(F(1)+F(1, 2**(i % 6))) for i in range(17)]
        result = certify(b, x, m, [F(i, 17) for i in range(17)])
        self.assertTrue(any('rational column span' in text for _, text in result['rank_proofs']))

    def test_inactive(self):
        b, _, m, z = prices()
        result = certify(b, b, m, z)
        self.assertEqual(result['pi'], [0.5]*17)
        self.assertEqual(result['rank'], 0)

    def test_equal_row_rank_bound(self):
        b = [1., 2.]*8+[1.]
        x = [2., 4.]*8+[2.]
        m = [1.]*17
        result = certify(b, x, m, list(map(lambda i: F(i, 17), range(17))))
        self.assertLessEqual(result['rank'], 2)

    def test_constant_score_and_zero_geometry(self):
        b, x, m, _ = prices()
        result = certify(b, x, m, [F(1, 2)]*17)
        self.assertEqual(result['pi'], [0.5]*17)
        self.assertIsNone(geometry(result, result)['cosine'])

    def test_posthoc_positive_support(self):
        b, x, m, z = prices()
        result = certify(b, x, m, z, weights=[F(1, 34) if i % 2 else 0 for i in range(17)],
                         input_delta=[F(i-8, 20) for i in range(17)])
        self.assertTrue(all(result['pi'][i] == .5 for i in range(0, 17, 2)))
        self.assertTrue(all(0 <= p <= 1 for p in result['pi']))

    def test_empty_posthoc(self):
        b, x, m, z = prices()
        result = certify(b, x, m, z, weights=[0]*17, input_delta=[F(1, 4)]*17)
        self.assertTrue(result['empty_posthoc'])

    def test_invalid_dimensions(self):
        b, x, m, z = prices()
        with self.assertRaises(ValueError):
            certify(b[:16], x, m, z)

    def test_exact_saved_mu_required(self):
        b, x, m, z = prices()
        m[0] = F(1, 3)
        with self.assertRaises(ValueError):
            certify(b, x, m, z)

    def test_posthoc_input_bound(self):
        b, x, m, z = prices()
        with self.assertRaises(ValueError):
            certify(b, x, m, z, input_delta=[1]*17)

    def test_posthoc_uses_ideal_not_saved(self):
        from posthoc import geometric_control
        b, x, m, z = prices()
        base = certify(b, x, m, z)
        weights = [F(1, 34) if i % 2 else 0 for i in range(17)]
        ideal = geometric_control(b, x, m, z, weights)
        saved = certify(b, x, m, z, weights=weights,
                        input_delta=[F.from_float(p)-F(1, 2) for p in base['pi']])
        differences = [a-b for a, b in zip(ideal['_delta'], saved['_delta'])]
        self.assertTrue(any(v.a > 0 or v.b < 0 for v in differences))
        self.assertEqual(ideal['status'], 'CERTIFIED')

    def test_wrong_balance_is_not_tolerated(self):
        with self.assertRaises(NumericalStop):
            balances([[mp.iv.mpf(1)] for _ in range(17)], [mp.iv.mpf(1)]*17,
                     [mp.iv.mpf('0.01')]*17)

    def test_U_readdressing_is_not_scalar_shrink(self):
        b, x, m, _ = prices()
        h = [F(i % 7-3, 5) for i in range(17)]
        d = certify(b, x, m, [(1+v)/2 for v in h])
        u = certify(b, x, m, [(1+v*F(i % 3, 3))/2 for i, v in enumerate(h)])
        cross = [d['_delta'][i]*u['_delta'][j]-d['_delta'][j]*u['_delta'][i]
                 for i in range(17) for j in range(i)]
        self.assertTrue(any(v.a > 0 or v.b < 0 for v in cross))
        self.assertIsNotNone(geometry(d, u)['cosine'])

    def test_interval_refinement_has_hard_stop(self):
        from projection import projector
        mp.iv.dps = 96
        # Deliberately dependent non-rational columns not covered by an exact
        # identity certificate: no epsilon-based acceptance of a fake rank.
        l = log(2)
        rows = [[real(1), real(i), l*real(i), real(i*i), l*real(i*i)] for i in range(3)]
        with self.assertRaises(NumericalStop):
            projector(rows, [mp.iv.mpf(1)]*3, False, {})


if __name__ == '__main__':
    unittest.main(verbosity=2)

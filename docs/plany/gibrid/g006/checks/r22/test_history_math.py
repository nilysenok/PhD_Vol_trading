import unittest
from fractions import Fraction as F
from datetime import date
from mpmath import iv
import state
import fit
import intervals as num
import test_part02
from history_expressions import MarketExpression, CoarseModel, Loadings
from history_menu import menu, enable_pure_projection_cache


class HistoricalMath(unittest.TestCase):
    def test_market_interval_contains_exact(self):
        new = [F(i + 1, i + 3) for i in range(22)]
        old = [F(i + 2, i + 4) for i in range(22)]
        exact = state.market(new, old)
        expression = MarketExpression(new, old)
        iv.dps = 96
        for key, value in expression.evaluate(iv).items():
            lo, hi = num.endpoints(value)
            self.assertLessEqual(lo, exact['T_' + key])
            self.assertGreaterEqual(hi, exact['T_' + key])

    def test_compiled_coarse_matches_old_rn64(self):
        rows = test_part02.M1().synthetic_training()
        query = dict(B=.002, X=.003, errors=[F(1, 3)] * 22)
        expected = fit.coarse(rows, query, date(2015, 4, 1))
        model = CoarseModel(rows)
        self.assertEqual(model.predict(query)['mu_saved'], expected['mu_saved'])
        self.assertEqual(model.predict(query)['mu_saved'], expected['mu_saved'])

    def test_compiled_coarse_zero_and_cold(self):
        rows = test_part02.M1().synthetic_training()
        query = dict(B=.002, X=.003, errors=[])
        self.assertEqual(CoarseModel(rows[:21]).predict(query)['mu_saved'], .002)
        for row in rows:
            row['Y'] = 0.
        self.assertEqual(CoarseModel(rows).predict(query)['mu_saved'], 0.)

    def test_cache_preserves_projection(self):
        b, x, mu = test_part02.prices()
        z = test_part02.build_z([F(i % 4, 4) for i in range(17)])
        before = num.issue(b, x, mu, z)
        enable_pure_projection_cache()
        after = num.issue(b, x, mu, z)
        self.assertEqual(before, after)

    def test_deferred_loading_contains_exact(self):
        rows = []
        exact_rows = []
        for i in range(22):
            new, old = [F(j + i + 1, j + 4) for j in range(22)], [F(1)] * 22
            expression = MarketExpression(new, old)
            exact = state.market(new, old)
            row = dict(target_idx=i, Y=F(i + 2, 1000), mu_old=.002, market_expr=expression)
            rows.append(row)
            exact_rows.append(dict(row, T=exact['T_S']))
        load = Loadings(['AFLT'], {'AFLT': rows})
        iv.dps = 96
        centers, betas = load.evaluate(iv)
        expected_center, expected_beta = fit.loading(exact_rows, 'T')
        for actual, expected in [(centers['S'][0], expected_center), (betas['S'][0], expected_beta)]:
            lo, hi = num.endpoints(actual)
            self.assertLessEqual(lo, expected)
            self.assertGreaterEqual(hi, expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)

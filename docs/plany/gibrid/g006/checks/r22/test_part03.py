from test_support import *
import contracts
import test_part02


class MoreM1(unittest.TestCase):
    def test_45_all_block_edges_prefix(self):
        blocks = contracts.blocks()
        self.assertEqual(len(blocks), 18)
        queries = sorted({date.fromisoformat(row[key]) - timedelta(days=int(key == 'stop'))
                          for row in blocks for key in ['cut', 'stop']})
        days = sorted({q + timedelta(days=k) for q in queries for k in [-2, -1, 0, 1]})
        observations = [(d, float(i + 1) / 1000) for i, d in enumerate(days)]
        for query in queries:
            full = state.replay('AFLT', observations, [query])
            prefix = [(d, y) for d, y in observations if d < query]
            self.assertEqual(full, state.replay('AFLT', prefix, [query]))

    def test_46_exclusive_source_block_and_cut(self):
        row = test_part02.M1().synthetic_training()[0]
        row['v'], row['received'] = date(2015, 3, 31), date(2015, 4, 1)
        self.assertTrue(fit.eligible(row, date(2015, 4, 1)))
        row['v'] = date(2015, 4, 1)
        self.assertFalse(fit.eligible(row, date(2015, 7, 1)))
        row['v'], row['received'] = date(2015, 3, 31), date(2015, 4, 2)
        self.assertFalse(fit.eligible(row, date(2015, 4, 1)))

    def test_47_real_log_price_identity(self):
        iv.dps = 96
        b, x, y = [num.interval(F(v)) for v in ['0.25', '0.5', '0.3']]
        loss = lambda f: y / f - iv.log(y / f) - 1
        direct = loss(b) - loss(x)
        pair = (1 / b - 1 / x) * y + iv.log(b / x)
        lo, hi = num.endpoints(direct - pair)
        self.assertLessEqual(lo, 0)
        self.assertGreaterEqual(hi, 0)

    def test_48_zero_and_missing_not_same_measure(self):
        rows = [dict(ticker=str(i), R=1, P=1) for i in range(17)]
        rows[0]['P'] = 0
        zero = state.measures(rows, 1)
        self.assertEqual(sum(zero['omegaR']), F(1))
        rows[0]['R'] = 0
        missing = state.measures(rows, 1)
        self.assertEqual(sum(missing['omegaR']), F(16, 17))
        self.assertIsNone(missing['nuR'])

    def test_49_silent_input_source_forbidden(self):
        for name in ['exact.py', 'intervals.py', 'fit.py', 'state.py', 'policies.py', 'contracts.py']:
            source = Path(__file__).with_name(name).read_text()
            self.assertNotIn('read_parquet', source)
            self.assertNotIn('pyarrow', source)
            self.assertNotIn('matrica_234', source)

    def test_50_posthoc_ideal_not_saved(self):
        b, x, mu = prices()
        z = build_z([F(i % 4, 4) for i in range(17)])
        ideal = num.ideal_delta_builder(b, x, mu, z)
        w = [F(i + 1, 17) for i in range(17)]
        post = num.issue(b, x, mu, z, weights=w, incoming=ideal)
        self.assertTrue(post['posthoc'])
        self.assertFalse(post['empty'])
        self.assertEqual(len(post['ideal_balance']), 5)

    def test_51_empty_posthoc_not_zero_direction(self):
        b, x, mu = prices()
        z = build_z([F(i % 4, 4) for i in range(17)])
        ideal = num.ideal_delta_builder(b, x, mu, z)
        empty = num.issue(b, x, mu, z, weights=[F(0)] * 17, incoming=ideal)
        zero = num.issue(b, x, mu, z, weights=[F(1)] + [F(0)] * 16, incoming=ideal)
        self.assertTrue(empty['empty'])
        self.assertIsNone(empty['pi'])
        self.assertFalse(zero['empty'])
        self.assertEqual(zero['pi'], [.5] * 17)

    def test_52_rotation_registered_direction(self):
        args = test_part02.M1().synthetic_menu()
        menu, _ = policies.issue_menu(*args, {'D': True, 'U': True, 'S': False})
        b, x, mu, errors = args[:4]
        d = [state.error_signals(row)['D'] for row in errors]
        u = [state.error_signals(row)['U'] for row in errors]
        expected_d = num.issue(b, x, mu, build_z(d[-1:] + d[:-1]))
        expected_u = num.issue(b, x, mu, build_z(u[-1:] + u[:-1]))
        self.assertEqual(menu['DC'], expected_d['pi'])
        self.assertEqual(menu['UC'], expected_u['pi'])

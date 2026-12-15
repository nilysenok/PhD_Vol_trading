from test_support import *

class M1(unittest.TestCase):
    def test_01_exact_span_and_rank(self):
        b, x, mu = prices()
        result = num.issue(b, x, mu, build_z([F(i, 17) for i in range(17)]))
        self.assertEqual(result['rank'], 5)
        self.assertEqual(result['dps'], 96)
        self.assertTrue(all(0 <= p <= 1 for p in result['pi']))
        path = Path(__file__).with_name('NUMERIC_CERTIFICATE_REPEAT_' + str(len(list(Path(__file__).parent.glob('NUMERIC_CERTIFICATE_REPEAT_*.json'))) + 1) + '.json')
        with path.open('x') as stream:
            json.dump(result, stream, indent=2)

    def test_02_constant_mu_dependency(self):
        b, x, _ = prices()
        obj = exact.canonical(b, x, [F(3)] * 17, [F(1)] * 17)
        self.assertEqual(obj['rank'], 4)

    def test_03_identical_price_ratios(self):
        b = [F(i + 1) for i in range(17)]
        x = [2 * v for v in b]
        obj = exact.canonical(b, x, [F(3)] * 17, [F(1)] * 17)
        self.assertTrue(obj['log_zero'])
        self.assertEqual(obj['rank'], 3)

    def test_04_equal_experts(self):
        b = [F(1)] * 17
        r = num.issue(b, b, b, build_z([F(1)] * 17))
        self.assertEqual(r['pi'], [.5] * 17)

    def test_05_constant_signal(self):
        b, x, mu = prices()
        r = num.issue(b, x, mu, build_z([F(1, 3)] * 17))
        self.assertEqual(r['pi'], [.5] * 17)

    def test_06_posthoc_weighted_projection(self):
        b, x, mu = prices()
        w = [F(0) if i == 0 else F(i + 1, 34) for i in range(17)]
        raw = [float(F((i % 3) - 1, 5)) for i in range(17)]
        r = num.issue(b, x, mu, build_z([F(0)] * 17), weights=w, incoming=raw)
        self.assertTrue(r['posthoc'])
        self.assertEqual(r['pi'][0], .5)

    def test_07_rounding_requires_certificate(self):
        iv.dps = 96
        with self.assertRaises(num.NumericalStop):
            num.round64(iv.mpf(['0.49', '0.51']))
        self.assertEqual(num.round64(iv.mpf('.5')), .5)

    def test_08_calendar_target_and_holiday(self):
        observations = [(date(2015, 1, 2), 1.), (date(2015, 1, 5), 2.)]
        r = state.replay('AFLT', observations, [date(2015, 1, 3), date(2015, 1, 4), date(2015, 1, 5)])
        self.assertEqual([x[1]['target_idx'] for x in r], [24, 24, 24])
        self.assertEqual(r[0][1], r[1][1])

    def test_09_physical_prefix_and_future(self):
        d = date(2015, 1, 1)
        old = [(d + timedelta(days=i), float(i + 1)) for i in range(30)]
        query = d + timedelta(days=10)
        original = state.replay('AFLT', old, [query])
        self.assertEqual(original, state.replay('AFLT', old[:10], [query]))
        mutated = old[:10] + [(day, 1.e20) for day, _ in old[10:]]
        self.assertEqual(original, state.replay('AFLT', mutated, [query]))

    def test_10_exact_ewma_and_invalid_positions(self):
        p = state.Prices('IRAO')
        p.receive(date(2015, 1, 19), .1)
        p.receive(date(2015, 1, 20), 1.e10)
        self.assertEqual(p.s, F.from_float(.1))
        p.receive(date(2015, 1, 21), .3)
        self.assertEqual(p.s, F(21, 23) * F.from_float(.1) + F(2, 23) * F.from_float(.3))
        self.assertEqual(p.issue(date(2015, 1, 22))['target_idx'], 26)

    def test_11_dedup_and_zeros(self):
        a = state.ErrorArchive()
        p = {'B': 1., 'X': 2., 'target_idx': 24}
        r = a.issue('E2016', '2015Q1', 'AFLT', date(2015, 1, 2), p, 1.)
        repeated = a.issue('E2016', '2015Q1', 'AFLT', date(2015, 1, 3), p, 1.)
        args = (date(2015, 2, 1), 0., date(2015, 1, 1), date(2015, 4, 1), date(2015, 2, 2))
        self.assertEqual(a.reveal(r, *args), 'ok')
        self.assertEqual(a.reveal(repeated, *args), 'duplicate')
        self.assertEqual(a.recent(), [F(-1, 2)])

    def test_12_pair_order_not_mean_variance(self):
        first = [F(i % 2) for i in range(22)]
        second = sorted(first)
        a, b = state.error_signals(first), state.error_signals(second)
        self.assertEqual(a['variance'], b['variance'])
        self.assertNotEqual(a['pair_u'], b['pair_u'])
        self.assertEqual(state.error_signals([F(1)] * 22)['pair_u'], F(10, 21))

    def test_13_market_same_mean_different_shape(self):
        flat = [F(1)] * 22
        spread = [F(1, 2), F(3, 2)] * 11
        r = state.market(spread, flat)
        self.assertEqual(r['mean'], F(1))
        self.assertEqual(r['tau'], F(1, 4))
        self.assertEqual(r['fixed'], F(0))

    def test_14_masks_and_measures(self):
        rows = [dict(ticker=str(i), R=1, P=int(i != 0)) for i in range(17)]
        w = state.measures(rows, 1)
        self.assertIsNone(w['nuP'])
        self.assertEqual(sum(w['nuR']), F(1))
        self.assertEqual(sum(w['omegaR']), F(1))

    def test_15_u_changes_direction(self):
        b, x, mu = prices()
        signs = [F((i % 5) - 2, 3) for i in range(17)]
        ud = [F(i, 16) for i in range(17)]
        d = num.issue(b, x, mu, build_z([(1 + z) / 2 for z in signs]))
        u = num.issue(b, x, mu, build_z([F(1, 2) + z * (1 - v) / 2 for z, v in zip(signs, ud)]))
        dv, uv = np.array(d['pi']) - .5, np.array(u['pi']) - .5
        self.assertGreater(np.linalg.norm(uv - dv * np.dot(uv, dv) / np.dot(dv, dv)), 1.e-6)

    def test_16_lottery_not_mean_price(self):
        import math
        y, b, x, p = 2., 1., 4., .5
        loss = lambda f: y / f - math.log(y / f) - 1
        self.assertNotEqual((1 - p) * loss(b) + p * loss(x), loss((1 - p) * b + p * x))

    def test_17_exact_log_dependence(self):
        b = [F(1)] * 17
        x = [F(2) ** (i + 1) for i in range(17)]
        a = [1 / u - 1 / v for u, v in zip(b, x)]
        mu = [F(i + 1) / v for i, v in enumerate(a)]
        obj = exact.canonical(b, x, mu, [F(1)] * 17)
        self.assertTrue(obj['log_zero'])
        self.assertEqual(obj['rank'], 4)

    def test_18_refinement_and_half_even(self):
        midpoint = F(2 ** 53 + 1, 2 ** 54)
        value = midpoint + F(1, 10 ** 150)
        result = num.certify_scalar(lambda ctx: num.interval(value))
        self.assertEqual(result['dps'], 192)
        self.assertEqual(len(result['refinements']), 1)
        self.assertEqual(num.certify_scalar(lambda ctx: num.interval(midpoint))['saved'], .5)

    def test_19_stop_after_768(self):
        value = F(2 ** 53 + 1, 2 ** 54) + F(1, 10 ** 900)
        with self.assertRaises(num.NumericalStop) as caught:
            num.certify_scalar(lambda ctx: num.interval(value))
        self.assertIn('768', str(caught.exception))

    def test_20_zero_signal_and_saved_complement(self):
        b, x, mu = prices()
        result = num.issue(b, x, mu, build_z([F(1, 2)] * 17))
        self.assertEqual(result['pi'], [.5] * 17)
        self.assertEqual(result['pi_N'], [.5] * 17)

    def test_21_repeated_reveal(self):
        archive = state.ErrorArchive()
        record = archive.issue('E2016', '2015Q1', 'AFLT', date(2015, 1, 2), {'B': 1., 'X': 2., 'target_idx': 24}, 1.)
        args = (date(2015, 2, 1), 0., date(2015, 1, 1), date(2015, 4, 1), date(2015, 2, 2))
        self.assertEqual(archive.reveal(record, *args), 'ok')
        self.assertEqual(archive.reveal(record, *args), 'duplicate')
        self.assertEqual(len(archive.errors), 1)



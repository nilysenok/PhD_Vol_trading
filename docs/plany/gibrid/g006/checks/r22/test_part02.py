from test_support import *

class M1(unittest.TestCase):
    def synthetic_training(self, count=30):
        start = date(2015, 1, 1)
        rows = []
        for i in range(count):
            rows.append(dict(B=float(F(i % 3 + 1, 1000)), X=float(F(i % 5 + 2, 1000)),
                             errors=[F(i % 7 - 3, 10), F(i % 4, 10)],
                             Y=float(F(i % 6, 1000)), target_idx=i,
                             s=start + timedelta(days=i), v=start + timedelta(days=i + 23),
                             received=start + timedelta(days=i + 24),
                             block_cut=start, block_stop=date(2015, 4, 1)))
        return rows

    def test_22_coarse_fit_and_saved_mu(self):
        rows = self.synthetic_training()
        query = dict(B=.002, X=.003, errors=[F(1, 3)] * 22)
        result = fit.coarse(rows, query, date(2015, 4, 1))
        self.assertFalse(result['cold'])
        self.assertTrue(result['mu_saved'] >= 0)
        self.assertEqual(result['n'], 30)
        self.assertTrue(result['structural_constants'][0])

    def test_23_coarse_cold_and_zero(self):
        rows = self.synthetic_training()
        query = dict(B=.002, X=.003, errors=[])
        cold = fit.coarse(rows[:21], query, date(2015, 4, 1))
        self.assertEqual(cold['mu_saved'], query['B'])
        for row in rows:
            row['Y'] = 0.
        zero = fit.coarse(rows, query, date(2015, 4, 1))
        self.assertEqual(zero['mu_saved'], 0.)

    def test_24_fit_boundary_and_duplicates(self):
        rows = self.synthetic_training()
        future = dict(rows[0], v=date(2015, 4, 1), received=date(2015, 4, 2))
        query = dict(B=.002, X=.003, errors=[])
        a = fit.coarse(rows, query, date(2015, 4, 1))
        b = fit.coarse(rows + [future], query, date(2015, 4, 1))
        self.assertEqual(a['mu_saved'], b['mu_saved'])
        duplicated = [dict(rows[0]) for _ in range(30)]
        self.assertTrue(fit.coarse(duplicated, query, date(2015, 4, 1))['cold'])

    def test_25_fit_physical_prefix(self):
        rows = self.synthetic_training(60)
        query = dict(B=.002, X=.003, errors=[])
        cut = date(2015, 3, 1)
        a = fit.coarse(rows, query, cut)
        prefix = [r for r in rows if r['v'] < cut]
        self.assertEqual(a['mu_saved'], fit.coarse(prefix, query, cut)['mu_saved'])
        for row in rows:
            if row['v'] >= cut:
                row['Y'] = 1.e20
        self.assertEqual(a['mu_saved'], fit.coarse(rows, query, cut)['mu_saved'])

    def test_26_loading_exact_and_constant(self):
        rows = [dict(target_idx=i, T=F(i), Y=F(2 * i + 1), mu_old=1.) for i in range(22)]
        center, beta = fit.loading(rows, 'T')
        self.assertGreater(beta, 0)
        for row in rows:
            row['T'] = F(0)
        self.assertEqual(fit.loading(rows, 'T'), (F(0), F(0)))

    def test_27_recipient_exclusion_and_eight(self):
        values = {str(i): float(i + 1) for i in range(10)}
        bases = {str(i): 1. for i in range(10)}
        first = state.donor_market(values, bases, '0')
        values['0'] = 1.e20
        self.assertEqual(first, state.donor_market(values, bases, '0'))
        values.pop('9')
        self.assertIsNotNone(state.donor_market(values, bases, '0'))
        values.pop('8')
        self.assertIsNone(state.donor_market(values, bases, '0'))

    def test_28_full_rank_zero_projector(self):
        b, x, mu = prices()
        result = num.issue(b[:3], x[:3], mu[:3], build_z([F(1), F(0), F(1, 2)]))
        self.assertEqual(result['rank'], 3)
        self.assertEqual(result['pi'], [.5] * 3)

    def test_29_uv_bound(self):
        b, x, mu = prices()
        e = [F(i - 8, 4) for i in range(17)]
        z = lambda ctx: [ctx.mpf('.5') + num.interval(state.g(v)) / (2 * (1 + ctx.sqrt(num.interval(abs(v))))) for v in e]
        result = num.issue(b, x, mu, z)
        self.assertTrue(all(0 <= p <= 1 for p in result['pi']))

    def test_30_scaled_original_balances(self):
        b = [F(1, 10 ** 12)] * 17
        x = [F(i + 2, 10 ** 12) for i in range(17)]
        mu = [F(i + 3, 10 ** 12) for i in range(17)]
        result = num.issue(b, x, mu, build_z([F(i % 4, 4) for i in range(17)]))
        self.assertEqual(len(result['saved_balance']), 5)
        self.assertEqual(len(result['ideal_balance']), 5)

    def test_31_january_target_unreachable(self):
        # At most 20 unique daily positions from January 1 through January 20.
        positions = [date(2015, 1, 1) + timedelta(days=i) for i in range(20)]
        for query in positions:
            u = sum(day < query for day in positions)
            self.assertGreater(u + 23, len(positions))

    def synthetic_menu(self):
        b, x, mu = prices()
        errors = [[F((i + j) % 7 - 3, 5) for j in range(22)] for i in range(17)]
        market = {c: [F((i % 5) - 2, 5) for i in range(17)] for c in ['S', 'M', 'F']}
        centers = {c: [F(0)] * 17 for c in ['S', 'M', 'F']}
        betas = {c: [F((i % 4) + 1, 1000) for i in range(17)] for c in ['S', 'M', 'F']}
        return b, x, mu, errors, market, centers, betas

    def test_32_menu_complete_and_ready_flags(self):
        args = self.synthetic_menu()
        menu, cert = policies.issue_menu(*args, {'D': True, 'U': True, 'S': False})
        self.assertEqual(list(menu), policies.MENU)
        self.assertEqual(menu['B'], [0.] * 17)
        self.assertEqual(menu['X'], [1.] * 17)
        self.assertEqual(menu['Q0'], [.5] * 17)
        self.assertEqual(menu['S'], [.5] * 17)
        self.assertNotEqual(menu['D'], [.5] * 17)
        self.assertEqual(len(menu), 17)

    def test_33_full_synthetic_issue(self):
        menu, cert = policies.issue_menu(*self.synthetic_menu(), {'D': True, 'U': True, 'S': True})
        self.assertEqual(len(menu), 17)
        self.assertEqual(len(cert), 11)
        self.assertTrue(all(0 <= p <= 1 for group in menu.values() for p in group))

    def test_34_no_fine_read_when_cold(self):
        b, x, mu = prices()
        menu, _ = policies.issue_menu(b, x, mu, None, None, None, None, {'D': False, 'U': False, 'S': False})
        self.assertTrue(all(menu[name] == [.5] * 17 for name in policies.MENU if name not in ['B', 'X']))

    def test_35_u_fine_permutation_preserves_coarse(self):
        first = [F(-1), F(1)] * 10 + [F(0), F(1)]
        second = sorted(first[:-1]) + [first[-1]]
        record = lambda errors: dict(B=.002, X=.003, errors=errors)
        self.assertEqual(fit.tokens(record(first)), fit.tokens(record(second)))
        self.assertEqual(state.error_signals(first)['D'], state.error_signals(second)['D'])
        self.assertNotEqual(state.error_signals(first)['U'], state.error_signals(second)['U'])

    def test_36_form_fine_preserves_mean_and_fixed(self):
        old = [F(1)] * 22
        first, second = state.market(old, old), state.market([F(1, 2), F(3, 2)] * 11, old)
        self.assertEqual(first['T_M'], second['T_M'])
        self.assertEqual(first['T_F'], second['T_F'])
        self.assertNotEqual(first['T_S'], second['T_S'])

    def test_37_break_only_input_not_new_target_filter(self):
        p = state.Prices('IRAO')
        p.receive(date(2015, 1, 20), 1.)
        self.assertFalse(p.initialized)
        self.assertEqual(p.issue(date(2015, 1, 21))['u'], 1)
        # Labels use finite nonnegative Y; zero is distinct from invalid.
        rows = self.synthetic_training()
        self.assertTrue(fit.eligible(dict(rows[0], Y=0.), date(2015, 4, 1)))
        self.assertFalse(fit.eligible(dict(rows[0], Y=float('nan')), date(2015, 4, 1)))

    def test_38_d_sign_coarse_compatible(self):
        first = [F(-1), F(1)] * 11
        second = [-v for v in first]
        record = lambda errors: dict(B=.002, X=.003, errors=errors)
        self.assertEqual(fit.tokens(record(first)), fit.tokens(record(second)))
        self.assertNotEqual(state.error_signals(first)['D'], state.error_signals(second)['D'])

    def test_39_unique_date_guard(self):
        p = state.Prices('AFLT')
        p.receive(date(2015, 1, 1), 0.)
        with self.assertRaises(AssertionError):
            p.receive(date(2015, 1, 1), 1.)

    def test_40_mask_breaks_live_balance(self):
        b, x, mu = prices()
        original = num.issue(b, x, mu, build_z([F(i % 4, 4) for i in range(17)]))
        delta = [p - .5 for p in original['pi']]
        chosen = next(i for i, d in enumerate(delta) if d != 0)
        weights = [F(int(i == chosen)) for i in range(17)]
        after = num.issue(b, x, mu, build_z([F(0)] * 17), weights=weights, incoming=delta)
        self.assertNotEqual(delta[chosen], 0)
        self.assertEqual(after['pi'], [.5] * 17)

    def test_41_n_complement_rounding_recorded(self):
        b, x, mu = prices()
        result = num.issue(b, x, mu, build_z([F(i % 4, 4) for i in range(17)]))
        self.assertEqual(len(result['complement_saved_residual']), 17)
        self.assertEqual(len(result['complement_saved_balance']), 5)
        self.assertEqual(len(result['rounding_a_coefficients']), 17)
        self.assertEqual(len(result['rounding_l_coefficients']), 17)


    def test_42_nonfinite_interval_rejected(self):
        iv.dps = 96
        with self.assertRaises(num.NumericalStop):
            num.endpoints(iv.mpf(['-inf', 'inf']))

    def test_43_overflow_rounding_stops(self):
        iv.dps = 96
        with self.assertRaises(num.NumericalStop):
            num.round64(num.interval(F(2) ** 2000))

    def test_44_direct_gram_crosscheck(self):
        from mpmath import mp
        mp.dps = 160
        bf, xf, mf = [list(map(float, seq)) for seq in prices()]
        cv = lambda v: mp.mpf(v.as_integer_ratio()[0]) / v.as_integer_ratio()[1]
        b, x, mu = [[cv(v) for v in group] for group in [bf, xf, mf]]
        a = [1 / u - 1 / v for u, v in zip(b, x)]
        lm = [mp.log(u / v) for u, v in zip(b, x)]
        matrix = mp.matrix([[1, v - u, ai, li, ai * m + li]
                            for u, v, ai, li, m in zip(b, x, a, lm, mu)])
        zf = [F(i % 4, 4) for i in range(17)]
        z = mp.matrix([mp.mpf(v.numerator) / v.denominator for v in zf])
        beta = mp.lu_solve(matrix.T * matrix, matrix.T * z)
        residual = z - matrix * beta
        expected = [float(mp.mpf('.5') + v / (2 * mp.sqrt(17))) for v in residual]
        result = num.issue(bf, xf, mf, build_z(zf))
        self.assertEqual(result['pi'], expected)

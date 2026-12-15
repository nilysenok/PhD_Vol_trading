import unittest
from datetime import date, timedelta
from fractions import Fraction as F
from collections import Counter
import math
from real import real, rn64
from model import (Prices, error, old_errors, phi, market_window, donor_mean,
                   training_rows, history_stage, evaluate_stage, personal_scores)
from protocol import representative, masks_weights, ledger_skeleton, POLICIES, menu


def record(day, tp, received=None, target=1, valid=True):
    return {'branch': 'E_SYNTHETIC', 'block': 'SYNTHETIC_Q1', 'ticker': 'SYNTHETIC',
            's': day, 'tp': tp, 'received': received or tp+timedelta(days=1),
            'target_idx': target, 'valid': valid, 'B': 1., 'X': 2., 'Y': 3.,
            'block_cut': date(2015, 1, 1), 'block_stop': date(2015, 4, 1)}


class ClockTests(unittest.TestCase):
    def test_calendar_holiday_target(self):
        state = Prices()
        state.receive(date(2015, 1, 2), 1.)
        friday = state.issue(date(2015, 1, 3))
        sunday = state.issue(date(2015, 1, 4))
        self.assertEqual(friday, sunday)
        self.assertEqual(sunday['target_idx'], 24)

    def test_empty_issue(self):
        self.assertEqual(Prices().issue(date(2015, 1, 1))['target_idx'], 23)

    def test_bad_positions_not_compressed(self):
        state = Prices()
        for i in range(23):
            state.receive(date(2015, 1, 1)+timedelta(days=i), 100. if i == 0 else None)
        issued = state.issue(date(2015, 2, 1))
        self.assertEqual(issued['B'], 1e-12)
        self.assertEqual(issued['X'], 100.)
        self.assertEqual(issued['u'], 23)

    def test_EWMA_init_once(self):
        state = Prices()
        state.receive(date(2015, 1, 1), 2.)
        self.assertEqual(state.S, 2)
        state.receive(date(2015, 1, 2), 0.)
        self.assertEqual(state.S, F(42, 23))

    def test_IRAO_special_position(self):
        state = Prices()
        state.receive(date(2015, 1, 20), 100., 'IRAO')
        self.assertEqual(state.issue(date(2015, 1, 21))['B'], 1e-12)
        self.assertEqual(state.issue(date(2015, 1, 21))['u'], 1)

    def test_no_same_date_receipt(self):
        state = Prices()
        state.receive(date(2015, 1, 2), 2.)
        with self.assertRaises(ValueError):
            state.issue(date(2015, 1, 2))

    def test_prefix_physical_and_future_replacement(self):
        cut = date(2015, 2, 1)
        raw = [(date(2015, 1, 1)+timedelta(days=i), float(i+1)) for i in range(50)]
        def prefix(records):
            state = Prices()
            # Filter physically before feeding any state or feature.
            for d, value in records:
                if d < cut:
                    state.receive(d, value)
            return state.issue(cut)
        old = prefix(raw)
        short = prefix([(d, v) for d, v in raw if d < cut])
        changed = prefix([(d, v if d < cut else 1e99) for d, v in raw])
        self.assertEqual(old, short)
        self.assertEqual(old, changed)

    def test_tp_equals_cut_excluded(self):
        cut = date(2015, 3, 1)
        r = record(date(2015, 1, 1), cut, received=cut)
        self.assertEqual(training_rows([r], cut), [])
        self.assertEqual(old_errors([r], cut), [])

    def test_cross_block_excluded(self):
        r = record(date(2015, 3, 31), date(2015, 4, 1))
        self.assertEqual(old_errors([r], date(2015, 5, 1)), [])

    def test_error_uses_stored_prices(self):
        r = record(date(2015, 1, 1), date(2015, 1, 3))
        e = old_errors([r], date(2015, 2, 1))
        self.assertEqual(e[0].rational, F(1))
        self.assertEqual(error(1., 2., 0.).rational, F(-1, 2))

    def test_error_order_and_invalid_before_window(self):
        rows = [record(date(2015, 1, 1), date(2015, 1, 2)+timedelta(days=i),
                       target=i, valid=(i != 24)) for i in range(25)]
        for i, row in enumerate(rows):
            row['Y'] = float(i)
        result = old_errors(rows[::-1], date(2015, 3, 1))
        self.assertEqual(len(result), 22)
        self.assertEqual(result[0].rational, F(1, 2))
        self.assertEqual(result[-1].rational, F(11))

    def test_representative_before_label(self):
        a = record(date(2015, 1, 3), date(2015, 2, 1))
        b = record(date(2015, 1, 2), date(2015, 2, 1))
        b['Y'] = -1e99
        chosen = next(iter(representative([a, b]).values()))
        self.assertEqual(chosen['s'], date(2015, 1, 2))

    def test_duplicate_representative_stops(self):
        r = record(date(2015, 1, 1), date(2015, 1, 3))
        with self.assertRaises(ValueError):
            old_errors([r, r], date(2015, 2, 1))

    def test_phi_window_cap(self):
        self.assertEqual(phi(1., 2., list(range(30)))[-1], real(1))
        self.assertEqual(phi(1., 2., [])[-1], real(0))

    def test_market_no_future(self):
        cut = date(2015, 3, 1)
        rows = [{'date': date(2015, 1, 1)+timedelta(days=i), 'M': float(i+1), 'donors': 8}
                for i in range(90)]
        a = market_window(rows, cut)
        b = market_window([r for r in rows if r['date'] < cut], cut)
        c = market_window([dict(r, M=1e99) if r['date'] >= cut else r for r in rows], cut)
        self.assertEqual(a, b)
        self.assertEqual(a, c)

    def test_donors_exclude_self_and_minimum(self):
        rows = [('N'+str(i), float(i+1), 1.) for i in range(9)]
        self.assertEqual(donor_mean('N0', rows)['donors'], 8)
        self.assertFalse(donor_mean('N0', rows[:8])['ready'])

    def test_three_measures_not_substituted(self):
        R = [[True]*17, [True]*17]
        R[0][0] = False
        P = [r[:] for r in R]
        P[1][1] = False
        w = masks_weights(R, P)
        self.assertEqual(sum(sum(row) for row in w['omega_R']), F(33, 34))
        self.assertEqual(sum(sum(row) for row in w['nu_R']), 1)
        self.assertEqual(sum(sum(row) for row in w['nu_P']), 1)
        self.assertNotEqual(w['nu_R'], w['nu_P'])

    def test_no_personal_support_is_NA(self):
        R = [[True]*17]
        R[0][0] = False
        self.assertIsNone(masks_weights(R, R)['nu_R'])

    def test_ledger(self):
        rows = ledger_skeleton()
        counts = Counter(row[2] for row in rows)
        self.assertEqual(counts, dict(absolute=306, pair=918, posthoc=756, derived=972))
        self.assertEqual(len(POLICIES), 17)
        self.assertTrue(all(row[-2] == 0 and row[-1] == 'not_opened' for row in rows))

    def test_history_and_evaluate_guards(self):
        with self.assertRaises(PermissionError):
            history_stage()
        with self.assertRaises(PermissionError):
            evaluate_stage()

    def test_target_January20_unreachable(self):
        axis = [date(2015, 1, 1)+timedelta(days=i) for i in range(20)]
        self.assertEqual(len(axis), len(set(axis)))
        for s in axis:
            u = sum(d < s for d in axis)
            self.assertGreater(u+23, len(axis))

    def test_base_prices_remain_pure_when_groups_cold(self):
        groups = {r: [0.75]*17 for r in POLICIES if r not in ('B', 'X', 'Q0')}
        out = menu(groups, {'D': True, 'U': True, 'S': False})
        self.assertEqual(out['B'], [0.]*17)
        self.assertEqual(out['X'], [1.]*17)
        self.assertEqual(out['Q0'], [.5]*17)
        self.assertEqual(out['D'], [.75]*17)
        self.assertEqual(out['S'], [.5]*17)
        out = menu(groups, {'D': False, 'U': False, 'S': True})
        self.assertEqual(out['U'], [.5]*17)
        self.assertEqual(out['SG'], [.75]*17)

    def test_D_fine_substitution_preserves_coarse_phi(self):
        e = [1, -1]*11
        other = e[:]
        other[0], other[-1] = other[-1], other[0]
        self.assertEqual(phi(1., 2., e), phi(1., 2., other))
        self.assertNotEqual(personal_scores(e)['D'], personal_scores(other)['D'])

    def test_U_fine_substitution_preserves_coarse(self):
        e, other = [1, -1]*11, [1]*11+[-1]*11
        self.assertEqual(phi(1., 2., e), phi(1., 2., other))
        self.assertEqual(personal_scores(e)['D'], personal_scores(other)['D'])
        self.assertNotEqual(personal_scores(e)['U'], personal_scores(other)['U'])

    def test_S_fine_substitution_preserves_M_and_F(self):
        cut = date(2015, 3, 1)
        old = [{'date': date(2015, 1, 1)+timedelta(days=i), 'M': 1., 'donors': 8}
               for i in range(44)]
        alt = [dict(r, M=(.5 if i % 2 else 1.5)) if i >= 22 else r
               for i, r in enumerate(old)]
        left, right = market_window(old, cut), market_window(alt, cut)
        self.assertEqual(left['M'], right['M'])
        self.assertEqual(left['F'], right['F'])
        self.assertNotEqual(left['S'], right['S'])


if __name__ == '__main__':
    unittest.main(verbosity=2)

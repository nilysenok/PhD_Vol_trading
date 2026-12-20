"""Exact assertions for the independent S6-01 synthetic result."""
import unittest
from dataclasses import replace
from math import log

import peer01


class OracleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = peer01.oracle_results()

    def compare_group(self, group, expected):
        for name, value in expected.items():
            with self.subTest(field=name):
                actual = self.result[f'{group}.{name}']
                if isinstance(value, float):
                    self.assertAlmostEqual(actual, value, places=12)
                else:
                    self.assertEqual(actual, value)

    def test_exact_predicates(self):
        self.compare_group('prefix', {
            't': 31, 't_low_equal': 31, 't_low_below': 27, 't_close_equal': 31,
            'z': 121, 'z_escape': 57, 'z_width_equal': 121, 'z_width_above': 57,
            'z_quarters_equal': 121, 'z_lower_miss': 57, 'z_upper_miss': 57,
            'z_close_equal': 121, 'weighted_only': 17, 'unweighted_only': 9,
            'both_equal': 1, 'weighted_equal': 9, 'flat': 57, 'flat_reverse': 57,
            'distance_equal': 31, 'distance_above': 0, 'distance_zero': 0,
            'anchor_equal': True, 'anchor_missing': True, 'missing': True,
            'shifted': True, 'zero': True, 'all_zero': True, 'negative': True,
            'duplicate': True, 'invalid_ohlc': True,
        })

    def test_reference_from_generated_bars(self):
        net = log(1.02) - 0.001
        self.compare_group('ref', {
            'a14': 10, 'a20': 10, 'vbar20': 1, 'q0': 54, 'anchor': 328 / 3,
            'vote': 3, 'mask': 121, 'buy_minute': 1100, 'sell_minute': 610,
            'fee': .001, 'gross': log(1.02), 'net': net, 'portfolio_pp': 100 * net / 17,
            'missing': True, 'zero': True, 'cancel_vote': 0, 'last_down_anchor': 113,
            'last_down_legacy_level': 96.8, 'last_down_vote': 3, 'last_down_outside': True,
            'low_close_outside': True, 'missing_prefix': True, 'late_sell_minute': 620,
            'late_sell_net': log(1.01) - 0.001, 'next_day_sale': True, 'open_right_edge': True,
        })

    def test_phase_and_horizon_cases(self):
        self.compare_group('phase', dict.fromkeys((
            'open_1820', 'open_1830', 'div', 'open_1850', 'expired_next', 'pending',
            'expired_edge', 'active', 'occupied', 'sold_today', 'same_open_sale',
            'intervening_sale', 'future_prefix', 'same_open_div', 'bad_close_retains_open',
        ), True))

    def test_daily_cash_and_rank_attribution(self):
        self.compare_group('ledger', {
            'net': 210, 'k': 190, 'top': 20, 'tie_net': 211, 'tie_k': 191,
            'tie_early': True, 'tie_ticker': True, 'deduct_on_exit': True,
            'carry': True, 'part_net': 4, 'part_k': 3, 'part_top': 1, 'full_k': 1,
            'full_top': 5, 'rf_x': .017,
        })

    def test_future_changes_do_not_rewrite_prefix(self):
        original = peer01.synthetic_bars()
        signal = peer01.reference(original, peer01.DAY)
        self.assertEqual(signal[0], 'accepted')
        late_start = peer01.stamp(peer01.DAY, 1100)
        amended = tuple(replace(bar, volume=10 ** 6, dividend=0.25, blocked=True)
                        if bar.at >= late_start else bar for bar in original)
        self.assertEqual(peer01.reference(amended, peer01.DAY), signal)
        self.assertEqual(peer01.filters(signal[1], original, peer01.DAY),
                         peer01.filters(signal[1], amended, peer01.DAY))
        original_entry = peer01.entry(peer01.DAY, original, original[-1].at)
        amended_entry = peer01.entry(peer01.DAY, amended, amended[-1].at)
        self.assertEqual((original_entry.status, amended_entry.status), ('FILLED', 'DIV'))

    def test_outside_anchor_retains_own_reference_path(self):
        bars = peer01.synthetic_bars()
        target = peer01.stamp(peer01.DAY, 1060)
        bars = tuple(replace(bar, low=109, high=109, close=109)
                     if bar.at == target else bar for bar in bars)
        result = peer01._book(bars, bars[-1].at)
        self.assertEqual(result[3], 'OUTSIDE_ANCHOR')
        for branch in peer01.BRANCHES:
            self.assertEqual(result[5][branch], result[5]['REF'])
            self.assertEqual(result[6][branch], result[6]['REF'])

    def test_report_contains_only_scalars(self):
        self.assertEqual(len(self.result), 86)
        self.assertTrue(all(isinstance(value, (bool, float, int))
                            for value in self.result.values()))


if __name__ == '__main__':
    unittest.main()

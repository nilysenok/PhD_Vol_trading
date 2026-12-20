"""Synthetic fixtures only. Run with python3 -B test_peer70.py."""

import unittest

import numpy as np

from peer70 import Accumulator, _median_transition, execute, signals


def prices(close, k=None, end=None):
    close = np.asarray(close, dtype=float)
    if k is None:
        k = np.zeros(len(close), dtype=bool)
    if end is None:
        end = np.arange(len(close)) % 9 == 8
    return signals(close, close, close, close, k, end)


def book(rows=18, names=1):
    return (
        np.full((rows, names), 100.0),
        np.zeros((rows, names), dtype=bool),
        np.ones((rows, names), dtype=bool),
        np.zeros(rows, dtype=int),
    )


def events(result, key, asset=0):
    return [(i, int(x)) for i, x in enumerate(result[key][:, asset]) if x != 0]


class SignalsTest(unittest.TestCase):
    def test_a_warmup_and_missing_observation(self):
        close = list(np.exp(np.arange(51) * 0.001)) + [np.nan, 2.0, np.nan]
        output = prices(close)["A"]
        self.assertFalse(output[:52].any())
        np.testing.assert_array_equal(output[52:], [True, True])

    def test_a_exact_threshold_and_switch_resets(self):
        model = Accumulator()
        model.observe(5.25, rising=False)
        self.assertEqual(model.score, 5)
        self.assertFalse(model.active)
        model.observe(0.25, rising=True)
        self.assertTrue(model.active)
        self.assertEqual(model.score, 0)
        model.observe(-5.25, rising=True)
        self.assertFalse(model.active)
        self.assertEqual(model.score, 0)

    def test_a_zero_rms(self):
        close = [100.0] * 51 + [130.0]
        self.assertFalse(prices(close)["A"].any())

    def test_a_xd_requires_eligible_day_end_not_just_crossing(self):
        series = list(np.exp(np.arange(51) * .001)) + [2.0, 0.25, 0.25, 0.25]
        end = np.zeros(len(series), dtype=bool)
        end[-1] = True
        result = prices(series, end=end)
        np.testing.assert_array_equal(result["Axd"][-4:], [True, True, True, False])
        end[-1] = False
        self.assertTrue(prices(series, end=end)["Axd"][-1])
        k = np.zeros(len(series), dtype=bool)
        k[-1] = True
        end[-1] = True
        self.assertTrue(prices(series, k=k, end=end)["Axd"][-1])

    def test_b_d_are_distinct_and_f_uses_preexisting_days(self):
        close = [100.0] * (20 * 9) + [105.0] * 8 + [110.0]
        close += [111.0] + [np.nan] * 8
        result = prices(close)
        self.assertTrue(result["F"][180])
        self.assertFalse(result["D"][187])
        self.assertTrue(result["D"][188])
        self.assertFalse(result["B"][188])
        self.assertTrue(result["B"][189])
        self.assertTrue(result["D"][-1])
        self.assertTrue(result["B"][-1])

    def test_b_day_switch_off_wins_despite_hourly_break(self):
        close = [100.0] * (20 * 9) + [110.0] * 9
        close += [111.0] + [np.nan] * 8
        close += ([50.0] * 8 + [np.nan]) * 3 + [80.0] * 8 + [81.0]
        result = prices(close)
        self.assertTrue(result["B"][189])
        self.assertTrue(result["B"][-2])
        self.assertFalse(result["B"][-1])
        self.assertFalse(result["D"][-1])

    def test_b_documented_short_session_can_establish_d_permission(self):
        close = [100.0] * (20 * 9) + [105.0, 110.0, 111.0]
        end = np.arange(len(close)) % 9 == 8
        end[-2] = True
        result = prices(close, end=end)
        np.testing.assert_array_equal(result["D"][-3:], [False, True, True])
        np.testing.assert_array_equal(result["B"][-3:], [False, False, True])

    def test_b_repeated_d_break_does_not_replace_first_date(self):
        close = [100.0] * (20 * 9) + [109.0] * 8 + [110.0]
        close += [110.0] * 8 + [111.0]
        result = prices(close)
        self.assertFalse(result["B"][-2])
        self.assertTrue(result["B"][-1])

    def test_c_exact_nich_and_equal_price(self):
        self.assertTrue(_median_transition(True, [10] * 20 + [20] * 39 + [1]))
        self.assertFalse(_median_transition(False, [10] * 20 + [20] * 20 + [30] * 20))
        self.assertTrue(_median_transition(False, [10] * 20 + [20] * 20 + [30] * 19 + [31]))
        self.assertFalse(_median_transition(True, [10] * 20 + [20] * 20 + [30] * 19 + [1]))

    def test_c_first_possible_entry_is_sixtieth_good_bar(self):
        close = [10] * 20 + [20] * 20 + [30] * 19 + [np.nan, 31]
        result = prices(close)
        self.assertFalse(result["C"][:-1].any())
        self.assertTrue(result["C"][-1])
        self.assertFalse(result["Cd"][:-1].any())
        self.assertTrue(result["Cd"][-1])

    def test_future_changes_do_not_change_prior_signal(self):
        close = np.arange(100, 370, dtype=float)
        altered = close.copy()
        altered[210:] = 0.5
        a, b = prices(close), prices(altered)
        for key in a:
            np.testing.assert_array_equal(a[key][:210], b[key][:210])


class ExecutionTest(unittest.TestCase):
    def test_delays_close_inside_day_and_at_session_end(self):
        o, x, r, m = book()
        x[0:4] = True
        x[8:] = True
        fast = execute(o, x, r, m)
        slow = execute(o, x, r, m, entry=2, exit=2)
        self.assertEqual(events(fast, "orders"), [(0, 1), (4, -1), (8, 1)])
        self.assertEqual(events(fast, "fills"), [(2, 1), (6, -1), (9, 1)])
        self.assertEqual(events(slow, "fills"), [(3, 1), (7, -1), (10, 1)])

    def test_close_at_coincident_opening_cannot_cancel_already_filled_buy(self):
        o, x, r, m = book()
        x[0] = True
        result = execute(o, x, r, m)
        self.assertEqual(events(result, "fills"), [(2, 1), (3, -1)])
        self.assertEqual(events(result, "orders"), [(0, 1), (1, -1)])

    def test_missing_opening_drops_entry_then_retries_on_new_close(self):
        o, x, r, m = book()
        x[:] = True
        o[2, 0] = np.nan
        result = execute(o, x, r, m)
        self.assertEqual(events(result, "orders"), [(0, 1), (1, 1)])
        self.assertEqual(events(result, "fills"), [(3, 1)])

    def test_exit_persists_through_missing_open_and_reactivation(self):
        o, x, r, m = book()
        x[:4] = True
        x[5:] = True
        o[6:8, 0] = np.nan
        result = execute(o, x, r, m)
        self.assertEqual(events(result, "fills")[:2], [(2, 1), (8, -1)])
        self.assertTrue(result["held"][7, 0])
        self.assertFalse(result["held"][8, 0])
        self.assertEqual(events(result, "fills")[2], (9, 1))

    def test_month_right_k0_and_k1_and_special_order_omission(self):
        o, x, r, m = book(18, 2)
        x[:] = True
        r[:9, 1] = False
        r[9:, 0] = False
        m[9:] = 1
        k0 = execute(o, x, r, m, k0=True)
        k1 = execute(o, x, r, m)
        self.assertEqual(events(k0, "fills", 0), [(2, 1), (9, -1)])
        self.assertEqual(events(k0, "fills", 1), [(9, 1)])
        self.assertEqual(events(k1, "fills", 1), [(11, 1)])
        self.assertEqual(events(k0, "orders", 1), [])
        self.assertEqual(events(k0, "orders", 0), [(0, 1)])
        delayed = execute(o, x, r, m, entry=2, exit=2, k0=True)
        self.assertEqual(events(delayed, "fills", 1), [(10, 1)])

    def test_still_held_exit_restricts_fourth_place(self):
        o, x, r, m = book(18, 4)
        x[:9, :3] = True
        x[9:, 1:] = True
        r[:9, 3] = False
        r[9:, 0] = False
        m[9:] = 1
        x[8, 3] = True
        o[9:11, 0] = np.nan
        result = execute(o, x, r, m, k0=True)
        self.assertTrue(np.all(result["held"].sum(axis=1) <= 3))
        self.assertEqual(events(result, "fills", 0), [(2, 1), (11, -1)])
        self.assertEqual(events(result, "fills", 3), [(11, 1)])

    def test_cancel_pending_buy_at_new_month(self):
        o, x, r, m = book()
        x[8:] = True
        r[9:] = False
        m[9:] = 1
        result = execute(o, x, r, m)
        self.assertEqual(events(result, "orders"), [(8, 1)])
        self.assertEqual(events(result, "fills"), [])

    def test_last_row_close_order_is_recorded_without_fill(self):
        o, x, r, m = book(9)
        x[:8] = True
        result = execute(o, x, r, m)
        self.assertEqual(events(result, "orders"), [(0, 1), (8, -1)])
        self.assertEqual(events(result, "fills"), [(2, 1)])
        self.assertTrue(result["held"][-1, 0])

    def test_gapped_position_and_commission_can_be_derived_from_fills(self):
        o, x, r, m = book(9)
        x[:4] = True
        o[2, 0] = 120
        o[6, 0] = 110
        result = execute(o, x, r, m)
        self.assertEqual(events(result, "fills"), [(2, 1), (6, -1)])
        previous_weight = np.r_[0, result["held"][:-1, 0]] / 3
        next_weight = result["held"][:, 0] / 3
        self.assertEqual(previous_weight[2], 0)
        self.assertEqual(next_weight[6], 0)
        self.assertAlmostEqual(np.abs(next_weight - previous_weight).sum() * .0005, .001 / 3)


if __name__ == "__main__":
    unittest.main()

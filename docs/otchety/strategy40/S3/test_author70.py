"""Artificial boundaries for the independent S3 round 70 implementation."""

import unittest

import numpy as np

from author70 import _accumulate, _robust_events, execute, signals


def hour_states(close, end=None, k=None, low=None, high=None):
    close = np.asarray(close, dtype=float)
    n = len(close)
    if end is None:
        end = np.arange(n) % 9 == 8
    if k is None:
        k = np.zeros(n, dtype=bool)
    return signals(
        close, close if high is None else high, close if low is None else low,
        close, k, end
    )


def book(rows=18, stocks=1):
    price = np.full((rows, stocks), 100.0)
    state = np.zeros(price.shape, dtype=bool)
    right = np.ones_like(state)
    month = np.zeros(rows, dtype=int)
    return price, state, right, month


class SignalsTest(unittest.TestCase):
    def test_accumulation_exact_threshold_and_reset(self):
        self.assertEqual(_accumulate(False, 4.25, 0, 1, True), (True, 0, 0))
        self.assertEqual(_accumulate(False, 4.25, 0, 1, False), (False, 5, 0))
        self.assertEqual(_accumulate(True, 0, 4.25, -1, True), (False, 0, 0))

    def test_a_52_valid_closes_and_zero_rms(self):
        history = 100 * np.exp(np.arange(51) * 0.001)
        close = np.r_[history, np.nan, history[-1] * 1.02]
        self.assertFalse(hour_states(close)["A"][:-1].any())
        self.assertTrue(hour_states(close)["A"][-1])
        self.assertFalse(hour_states(np.r_[np.full(51, 100), 200])["A"].any())

    def test_a_same_raw_return_has_different_signal_at_different_rms(self):
        quiet = 100 * np.exp(np.arange(51) * 0.001)
        volatile = 100 * np.exp(np.arange(51) * 0.01)
        self.assertTrue(hour_states(np.r_[quiet, quiet[-1] * 1.02])["A"][-1])
        self.assertFalse(hour_states(np.r_[volatile, volatile[-1] * 1.02])["A"][-1])

    def test_a_decline_updates_after_activation(self):
        history = 100 * np.exp(np.arange(51) * 0.001)
        close = np.r_[history, history[-1] * 1.02, history[-1] * 0.9]
        out = hour_states(close)
        self.assertTrue(out["A"][-2])
        self.assertFalse(out["A"][-1])
        self.assertTrue(out["Axd"][-1])

    def test_xd_waits_for_valid_ending_and_remembered_low_break(self):
        history = 100 * np.exp(np.arange(51) * 0.001)
        close = np.r_[history, history[-1] * 1.02, 10, np.nan, 11, 12]
        end = np.zeros(len(close), bool)
        end[-3] = end[-1] = True
        out = hour_states(close, end=end)
        self.assertTrue(out["Axd"][-4:-1].all())
        self.assertFalse(out["Axd"][-1])
        k = np.ones(len(close), bool)
        self.assertTrue(hour_states(close, end=end, k=k)["Axd"][-1])

    def test_b_needs_later_session_and_daily_exit_wins(self):
        # Prior daily low is 100; large closing-bar high on the final day
        # can coexist with a closing price below 100.
        close = np.repeat(np.r_[np.full(20, 100.0), 110, 120, 115], 9)
        low, high = close.copy(), close.copy()
        close[-1] = 90
        low[-1] = 90
        out = hour_states(close, low=low, high=high)
        self.assertTrue(out["D"][188])
        self.assertFalse(out["B"][188])
        self.assertTrue(out["B"][189])
        self.assertFalse(out["D"][-1])
        self.assertFalse(out["B"][-1])
        self.assertTrue(out["F"][180])

    def test_b_keeps_permission_after_partial_session(self):
        close = np.repeat(np.r_[np.full(20, 100.0), 110, 120], 9)
        close[-2] = np.nan
        close[-1] = 90
        out = hour_states(close)
        self.assertTrue(out["B"][-3:].all())
        self.assertTrue(out["D"][-3:].all())

    def test_b_end_marker_accepts_short_session_and_equality_is_not_break(self):
        close = np.r_[np.full(20, 100), 100, 110, 110, 120].astype(float)
        out = hour_states(close, end=np.ones(len(close), bool))
        self.assertFalse(out["D"][20])
        self.assertTrue(out["D"][21])
        self.assertFalse(out["B"][22])
        self.assertTrue(out["B"][23])

    def test_c_three_blocks_and_equality(self):
        close = np.r_[np.repeat([100, 110, 120], 20)].astype(float)
        close[-1] = 121
        out = hour_states(np.r_[close, 80])
        self.assertFalse(out["C"][:59].any())
        self.assertTrue(out["C"][59])
        self.assertFalse(out["C"][60])
        self.assertEqual(_robust_events(np.r_[np.repeat([100, 110, 110], 20)[:-1], 70]),
                         (False, False))
        self.assertEqual(_robust_events(np.repeat([100, 110, 120], 20)), (False, False))

    def test_cd_repeated_break_while_k_stays_active(self):
        close = np.r_[np.arange(100, 161), 80, 200].astype(float)
        k = np.ones(len(close), bool)
        out = hour_states(close, k=k)
        self.assertTrue(out["Cd"][50])
        self.assertFalse(out["Cd"][-2])
        self.assertTrue(out["Cd"][-1])

    def test_current_high_not_in_threshold_and_invalid_bar_freezes(self):
        close = np.r_[np.full(50, 100), 101, 100]
        high = np.r_[np.full(50, 100), 500, 60]
        out = hour_states(close, high=high)
        self.assertTrue(out["Cd"][50])
        self.assertTrue(out["Cd"][51])
        self.assertTrue(all(v.dtype == bool for v in out.values()))


class ExecutionTest(unittest.TestCase):
    def test_nominal_collision_executes_old_order_before_close(self):
        o, state, right, month = book()
        state[1:3] = True
        out = execute(o, state, right, month)
        self.assertEqual(out["orders"][1, 0], 1)
        self.assertEqual(out["fills"][3, 0], 1)
        self.assertEqual(out["orders"][3, 0], -1)
        self.assertEqual(out["fills"][5, 0], -1)
        self.assertTrue(out["held"][3:5, 0].all())

    def test_signal_false_at_previous_close_cannot_cancel_coincident_open(self):
        o, state, right, month = book()
        state[1] = True
        out = execute(o, state, right, month)
        self.assertEqual(out["fills"][3, 0], 1)
        self.assertEqual(out["orders"][2, 0], -1)
        self.assertEqual(out["fills"][4, 0], -1)

    def test_already_observed_false_cancels_stress_entry(self):
        o, state, right, month = book()
        state[1] = True
        out = execute(o, state, right, month, entry=2)
        self.assertEqual(out["orders"][1, 0], 1)
        self.assertFalse(out["fills"].any())

    def test_end_of_day_signal_is_known_before_first_open(self):
        o, state, right, month = book()
        state[8:] = True
        for delay, idx in ((1, 9), (2, 10)):
            out = execute(o, state, right, month, entry=delay)
            self.assertEqual(out["orders"][8, 0], 1)
            self.assertEqual(out["fills"][idx, 0], 1)

    def test_k0_new_right_and_k1_first_eligible_close(self):
        o, state, right, month = book()
        state[:] = True
        right[:9] = False
        month[9:] = 1
        fast = execute(o, state, right, month, k0=True)
        slow = execute(o, state, right, month)
        stress = execute(o, state, right, month, k0=True, entry=2)
        self.assertEqual(fast["fills"][9, 0], 1)
        self.assertFalse(fast["orders"].any())
        self.assertEqual(slow["orders"][9, 0], 1)
        self.assertEqual(slow["fills"][11, 0], 1)
        self.assertEqual(stress["fills"][10, 0], 1)

    def test_month_change_cancels_pending_even_if_right_kept(self):
        o, state, right, month = book()
        state[8:] = True
        month[9:] = 1
        out = execute(o, state, right, month)
        self.assertEqual(out["orders"][8, 0], 1)
        self.assertEqual(out["fills"][9, 0], 0)
        self.assertEqual(out["orders"][9, 0], 1)
        self.assertEqual(out["fills"][11, 0], 1)

    def test_lost_right_and_prior_exit_use_earliest_open(self):
        o, state, right, month = book()
        state[:8] = True
        right[9:] = False
        month[9:] = 1
        self.assertEqual(execute(o, state, right, month)["fills"][9, 0], -1)
        stress = execute(o, state, right, month, exit=2)
        self.assertEqual(stress["fills"][10, 0], -1)
        self.assertFalse(stress["orders"][9:].any())
        state[6:] = False
        stress = execute(o, state, right, month, exit=2)
        self.assertEqual(stress["fills"][9, 0], -1)

    def test_missing_entry_expires_then_new_close_can_retry(self):
        o, state, right, month = book()
        state[:] = True
        o[2, 0] = np.nan
        out = execute(o, state, right, month)
        self.assertEqual(out["orders"][0, 0], 1)
        self.assertEqual(out["orders"][1, 0], 1)
        self.assertEqual(out["fills"][2, 0], 0)
        self.assertEqual(out["fills"][3, 0], 1)

    def test_missing_exit_waits_and_is_not_rescinded(self):
        o, state, right, month = book()
        state[:] = True
        state[3, 0] = False
        o[5:7, 0] = np.nan
        out = execute(o, state, right, month)
        self.assertEqual(out["orders"][3, 0], -1)
        self.assertTrue(out["held"][2:7, 0].all())
        self.assertEqual(out["fills"][7, 0], -1)
        self.assertEqual(out["fills"][9, 0], 1)

    def test_capacity_tie_and_release_only_on_actual_exit(self):
        o, state, right, month = book(stocks=4)
        state[:, :3] = True
        state[3:, 3] = True
        state[3:, 0] = False
        o[5, 0] = np.nan
        out = execute(o, state, right, month)
        self.assertEqual(out["fills"][2].tolist(), [1, 1, 1, 0])
        self.assertEqual(out["fills"][5].tolist(), [0, 0, 0, 0])
        self.assertEqual(out["fills"][6].tolist(), [-1, 0, 0, 1])
        self.assertLessEqual(out["held"].sum(axis=1).max(), 3)

    def test_final_bar_can_order_without_fill(self):
        o, state, right, month = book(9)
        state[8] = True
        out = execute(o, state, right, month)
        self.assertEqual(out["orders"][8, 0], 1)
        self.assertFalse(out["fills"].any())
        state[:8] = True
        state[8] = False
        out = execute(o, state, right, month)
        self.assertEqual(out["orders"][8, 0], -1)
        self.assertTrue(out["held"][8, 0])

    def test_no_future_price_can_rewrite_earlier_orders(self):
        o, state, right, month = book()
        state[:] = True
        before = execute(o, state, right, month)
        o[5:] = np.nan
        after = execute(o, state, right, month)
        for key in before:
            np.testing.assert_array_equal(before[key][:5], after[key][:5])


if __name__ == "__main__":
    unittest.main()

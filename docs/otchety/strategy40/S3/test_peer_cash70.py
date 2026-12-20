"""Synthetic fixture tests for the independently implemented cash ledger."""

import unittest
from math import log, log1p

import numpy as np

from peer_cash70 import daily


SCALE = 17 / 3


def column(values):
    return np.asarray(values, dtype=float).reshape(-1, 1)


class CashTest(unittest.TestCase):
    def assert_row(self, ledger, index, p, g, cost, entries, present=True):
        self.assertAlmostEqual(ledger["P"][index, 0], p * SCALE)
        self.assertAlmostEqual(ledger["G"][index, 0], g * SCALE)
        self.assertAlmostEqual(ledger["C"][index, 0], cost * SCALE)
        self.assertAlmostEqual(ledger["E"][index, 0], entries * SCALE)
        self.assertEqual(ledger["M"][index, 0], present)

    def test_opening_entry_and_exit_split_intrabar_and_gap(self):
        ledger = daily(
            column([100, 120, 132, 140]),
            column([110, 125, 135, 160]),
            column([0, 0, 0, 0]),
            column([0, 1, 1, 0]),
        )
        self.assert_row(ledger, 0, 1 / 2, log(140 / 120), .001, 1)

    def test_old_holder_keeps_dividend_on_exit_new_buyer_does_not(self):
        # Column 0 sells before any intrabar return. Column 1 enters after
        # the overnight gap. Column 2 stays invested through and after it.
        o = np.tile([[100], [90]], (1, 3))
        c = np.tile([[100], [99]], (1, 3))
        div = np.tile([[0], [8]], (1, 3))
        held = np.array([[1, 0, 1], [0, 1, 1]])
        ledger = daily(o, c, div, held)
        expected = [log(.9) + log1p(8 / 90), log(1.1), log(.99) + log1p(8 / 90)]
        np.testing.assert_allclose(ledger["G"][0], np.array(expected) * SCALE)
        np.testing.assert_allclose(ledger["C"][0], np.array([.001, .0005, .0005]) * SCALE)
        np.testing.assert_allclose(ledger["E"][0], [SCALE] * 3)

    def test_overnight_gap_belongs_to_next_day_and_no_terminal_exit(self):
        o = column([100] * 9 + [120] * 9)
        c = column([100] * 9 + [120] * 8 + [132])
        held = column([0] * 8 + [1] * 10)
        div = column([0] * 9 + [3] + [0] * 8)
        ledger = daily(o, c, div, held)
        self.assert_row(ledger, 0, 1 / 9, 0, .0005, 1)
        self.assert_row(ledger, 1, 1, log(132 / 100) + log1p(3 / 120), 0, 0)

    def test_gap_across_intraday_and_entire_missing_day(self):
        nan = np.nan
        o = column([100, nan, 120] + [nan] * 15 + [140, 155])
        c = column([110, nan, 132] + [nan] * 15 + [150, 200])
        held = column([1] * 19 + [0])
        div = column([0, nan, 0] + [nan] * 15 + [5, 0])
        ledger = daily(o, c, div, held)
        self.assert_row(ledger, 0, 1, log(132 / 100), .0005, 1)
        self.assert_row(ledger, 1, 0, 0, 0, 0, present=False)
        self.assert_row(ledger, 2, .5, log(155 / 132) + log1p(5 / 140), .0005, 0)

    def test_partial_day_denominator_and_reentry(self):
        ledger = daily(
            column([10, 10, np.nan, 10, 10]),
            column([10, 10, np.nan, 10, 10]),
            column([0, 0, 0, 0, 0]),
            column([1, 0, 0, 1, 0]),
            fee=.001,
        )
        self.assert_row(ledger, 0, .5, 0, .004, 2)

    def test_multiple_names_and_missing_mask(self):
        o = np.array([[10, np.nan], [11, np.nan], [12, 100]])
        c = np.array([[10, np.nan], [12, np.nan], [12, 100]])
        positions = np.array([[0, 0], [1, 0], [0, 0]])
        ledger = daily(o, c, np.zeros_like(o), positions)
        self.assert_row(ledger, 0, 1 / 3, log(12 / 11), .001, 1)
        np.testing.assert_array_equal(ledger["M"], [[True, True]])
        self.assertEqual(ledger["P"][0, 1], 0)
        self.assertEqual(ledger["G"][0, 1], 0)

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            daily(column([1]), column([np.nan]), column([0]), column([0]))
        with self.assertRaises(ValueError):
            daily(column([np.nan]), column([np.nan]), column([0]), column([1]))
        with self.assertRaises(ValueError):
            daily(column([np.nan]), column([np.nan]), column([1]), column([0]))
        with self.assertRaises(ValueError):
            daily(column([1]), column([1]), column([-1]), column([0]))
        with self.assertRaises(ValueError):
            daily(column([1]), column([1]), column([0]), column([0.5]))
        with self.assertRaises(ValueError):
            daily(column([1]), column([1]), column([0]), column([0]), fee=-.001)

    def test_empty_panel_shape(self):
        empty = np.empty((0, 17))
        result = daily(empty, empty, empty, empty)
        self.assertEqual(set(result), {"P", "G", "C", "E", "M"})
        for value in result.values():
            self.assertEqual(value.shape, (0, 17))
        self.assertEqual(result["M"].dtype, np.dtype(bool))


if __name__ == "__main__":
    unittest.main()

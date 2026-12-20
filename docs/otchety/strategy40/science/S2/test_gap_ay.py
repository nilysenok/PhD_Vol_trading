"""Проверки разложения AY06 на искусственных ценах одной бумаги."""

import json
from math import log, log1p
import unittest

import numpy as np
import pandas as pd

if __package__:
    from .gap_ay import split_ay
else:
    from gap_ay import split_ay


def _frame(rows):
    f = pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close"])
    f["open"] = f["open"].astype(float)
    m = 60 * f.datetime.dt.hour + f.datetime.dt.minute
    f["sessiya"] = np.where(m.between(590, 1139), "osnovnaya", "other")
    return f


def example(extra, cross_day=None, opens=((590, 117), (600, 118)), reenter=False,
            buy_day="2016-03-04", late_index=121):
    days = np.busday_offset(np.datetime64(buy_day), np.arange(-199, extra + 1))
    stock, index = [], []
    for i, d in enumerate(days):
        x = 80 if i < 110 else 120
        w = 0.4 if i < 186 else 0.1
        if i > 199 and not reenter:
            w = 5
        stock.append((d + np.timedelta64(1120, "m"), x, x + w, x - w, x))
        y = x if i < 199 else 121 if i == 199 else late_index
        if cross_day is not None and i >= 199 + cross_day:
            y = 119
        index.append((d + np.timedelta64(1130, "m"), y, y + 1, y - 1, y))
        if i == 200:
            for minute, value in [(580, 15), *opens, (1140, 29)]:
                stock.append((d + np.timedelta64(minute, "m"), value, value, value, value))
    return _frame(stock[::-1]), _frame(index), days


class FirstOpen(unittest.TestCase):
    def test_weekend_two_opens_and_sale_at_first_close(self):
        frame, index, _ = example(2, 1)
        row, = split_ay("X", frame, index, [])
        self.assertEqual((row["buy"], row["next"], row["sell"]),
                         ("2016-03-04", "2016-03-07", "2016-03-07"))
        self.assertEqual((row["buy_lag"], row["sell_lag"]), (10, 10))
        self.assertEqual((row["f"], row["e"]), (590, 600))
        self.assertEqual((row["cross"], row["due"], row["nights"]), (True, False, 1))
        for letter, price in (("f", 117), ("e", 118)):
            self.assertAlmostEqual(row["pre_" + letter], log(price / 120))
            self.assertAlmostEqual(row["post_" + letter], log(120 / price))
        self.assertEqual(row["gross"], 0)
        self.assertEqual(row["net"], -0.001)
        self.assertEqual(set(row), set("ticker buy next sell nights buy_lag sell_lag cross due "
                                      "div_first div_after gross fee net f e pre_f post_f pre_e post_e".split()))
        self.assertEqual(json.loads(json.dumps(row, allow_nan=False)), row)

    def test_multiple_payments_and_two_transitions(self):
        frame, index, days = example(3, 3, ((600, 118), (630, 121)), late_index=130)
        events = [(days[199], 2), ("2016-03-06", 1), (days[200], 0.5), (days[202], 1)]
        row, = split_ay("X", frame, index, iter(events))
        self.assertEqual((row["sell"], row["f"], row["e"]), (str(days[-1]), 600, 630))
        first, later = log1p(3 / 120), log1p(0.5 / 120)
        self.assertAlmostEqual(row["div_first"], first)
        self.assertAlmostEqual(row["div_after"], later)
        for letter, price in (("f", 118), ("e", 121)):
            self.assertAlmostEqual(row["pre_" + letter], log(price / 120) + first)
            self.assertAlmostEqual(row["post_" + letter], log(120 / price) + later)
        self.assertAlmostEqual(row["net"], first + later - 0.001)

    def test_single_next_bar_has_no_second_open(self):
        frame, index, _ = example(4, 3, ())
        row, = split_ay("X", frame, index, [])
        self.assertEqual(row["f"], 1120)
        self.assertEqual((row["e"], row["pre_e"], row["post_e"]), (None, None, None))
        self.assertEqual(row["nights"], 3)

    def test_return_is_measured_to_original_close(self):
        frame, index, _ = example(4, 3, late_index=130)
        frame.loc[frame.datetime.eq(pd.Timestamp("2016-03-09 18:40")), "close"] = 122
        frame.loc[frame.datetime.eq(pd.Timestamp("2016-03-10 18:40")), "close"] = 116
        row, = split_ay("X", frame, index, [])
        self.assertAlmostEqual(row["gross"], log(122 / 120))
        self.assertAlmostEqual(row["post_f"], log(122 / 117))
        self.assertAlmostEqual(row["post_e"], log(122 / 118))
        self.assertAlmostEqual(row["net"], log(122 / 120) - 0.001)

    def test_no_silent_substitution(self):
        frame, index, _ = example(2, 2)
        first = frame.datetime == pd.Timestamp("2016-03-07 09:50")
        for bad in (0., np.inf, np.nan):
            frame.loc[first, "open"] = bad
            with self.assertRaisesRegex(ValueError, "opening price"):
                split_ay("X", frame, index, [])
        frame.loc[first, "sessiya"] = "other"
        with self.assertRaisesRegex(ValueError, "main session"):
            split_ay("X", frame, index, [])


class Closing(unittest.TestCase):
    def test_deadline_and_cross_on_same_close(self):
        for day in (None, 5):
            frame, index, _ = example(5, day)
            row, = split_ay("X", frame, index, [])
            self.assertEqual((row["cross"], row["due"], row["nights"]), (day == 5, True, 5))
            self.assertEqual(row["fee"], 0.001)

    def test_reentry_charges_two_distinct_sides_on_one_day(self):
        frame, index, days = example(6, 6, (), reenter=True)
        first, last = split_ay("X", frame, index, [])
        self.assertEqual((first["sell"], last["buy"]), (str(days[-2]),) * 2)
        self.assertEqual(last["sell"], str(days[-1]))
        self.assertFalse(first["cross"])
        self.assertTrue(last["cross"])
        self.assertEqual(first["fee"] + last["fee"], 0.002)

    def test_no_sale_is_created_at_right_edge(self):
        for length in (0, 2):
            frame, index, _ = example(length)
            row, = split_ay("X", frame, index, [])
            self.assertEqual((row["sell"], row["sell_lag"]), (None, None))
            self.assertEqual(row["fee"], 0.0005)
            self.assertEqual(row["nights"], length)
            self.assertEqual(row["f"] is None, length == 0)
            self.assertEqual(row["next"] is None, length == 0)
            json.dumps(row, allow_nan=False)

    def test_warmup_buy_is_outside_decomposition(self):
        frame, index, _ = example(2, 2, buy_day="2015-03-26")
        self.assertEqual(split_ay("X", frame, index, []), [])

    def test_missing_index_on_deadline(self):
        frame, index, days = example(5)
        index = index[index.datetime.dt.normalize() != days[-1]]
        row, = split_ay("X", frame, index, [])
        self.assertTrue(row["due"])
        self.assertIsNone(row["sell_lag"])


if __name__ == "__main__":
    unittest.main()

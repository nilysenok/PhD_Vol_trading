"""Вымышленные бары для проверки независимой AY06. Никаких внешних входов."""

import unittest
from itertools import product
from math import log, log1p

import numpy as np

if __package__:
    from . import ay_independent as ay
else:
    import ay_independent as ay


def bars(days, close, minute=1120, width=0.2):
    t = np.asarray(days, dtype="datetime64[D]") + np.asarray(minute, dtype="timedelta64[m]")
    c = np.broadcast_to(np.asarray(close, float), t.shape)
    return t.astype("datetime64[ns]"), c + width / 2, c - width / 2, c


def example(extra=0, end="2016-03-04"):
    # 200-е закрытие акции неизменно, на индексе возникло отставание.
    days = np.busday_offset(np.datetime64(end), np.arange(-199, extra + 1))
    c = np.repeat([80., 120.], [110, 90 + extra])
    i = c.copy()
    i[199:] = 121.
    widths = np.repeat([0.8, 0.2], [186, 14 + extra])
    return days, bars(days, c, width=widths), bars(days, i, 1130)


class Coverage(unittest.TestCase):
    def test_session_sort_and_auction(self):
        x = bars(["2016-01-11"] * 5, [50, 20, 10, 25, 30], [1140, 590, 580, 1130, 1120])
        s = ay._daily(x)
        self.assertEqual((s.first[0], s.last[0], s.count[0]), (590, 1130, 3))
        self.assertEqual((s.high[0], s.low[0], s.close[0]), (30.1, 19.9, 25.0))
        result = ay.ay06("X", (x[0].view("int64"), *x[1:]), x)
        self.assertEqual(result["last"][0], 1130)
        self.assertEqual(result["count"][0], 3)

    def test_input_cutoffs_apply_before_session_filter(self):
        valid = bars(["2014-06-02", "2015-03-27", "2021-12-30"], 55)
        result = ay.ay06("X", valid, valid)
        np.testing.assert_array_equal(result["days"], np.array(["2015-03-27", "2021-12-30"], "M8[D]"))
        for day in ("2014-06-01", "2021-12-31"):
            bad = bars([day, "2019-01-10"], 50, [1140, 600])
            with self.assertRaisesRegex(ValueError, "outside"):
                ay.ay06("X", bad, valid)
            with self.assertRaisesRegex(ValueError, "outside"):
                ay.ay06("X", valid, bad)
        for day in ("2014-06-01", "2021-12-30", "NaT"):
            with self.assertRaisesRegex(ValueError, "last_cum"):
                ay.ay06("X", valid, valid, [(day, 1)])

    def test_irao_keeps_consolidation_date_but_drops_earlier_warmup(self):
        days, stock, index = example(end="2015-10-26")
        self.assertEqual(str(days[0]), "2015-01-20")
        self.assertTrue(ay.ay06("IRAO", stock, index)["buy"][-1])
        _, stock, index = example(end="2015-10-23")
        self.assertFalse(ay.ay06("IRAO", stock, index)["buy"][-1])
        self.assertTrue(ay.ay06("X", stock, index)["buy"][-1])

    def test_malformed_bars_and_duplicates(self):
        good = bars(["2018-03-06"], 100)
        for bad in [bars(["2018-03-06"] * 2, 100), bars(["2018-03-06"], 100, 591),
                    bars(["2018-03-06"], np.nan), bars(["2018-03-06"], 0),
                    bars(["2018-03-06"], 100, 1140), bars(["NaT"], 100),
                    (good[0], *good[1:3], np.array([3, 5]))]:
            with self.assertRaises(ValueError):
                ay.ay06("X", bad, good)

    def test_warmup_position_does_not_repeat_entry(self):
        days, stock, index = example(1, "2015-03-26")
        stock = (*stock[:3], stock[3].copy())
        stock[3][-1] += 0.05
        result = ay.ay06("X", stock, index)
        self.assertEqual(result["days"].tolist(), days[-1:].tolist())
        self.assertEqual(result["poz"].tolist(), [1])
        self.assertFalse(result["buy"].any())
        self.assertEqual(result["kom"][0], 0)
        self.assertAlmostEqual(result["gro"][0], log(120.05 / 120))


class Conditions(unittest.TestCase):
    def test_later_index_close_changes_entry(self):
        days, stock, index = example()
        flat = ay.ay06("X", stock, bars(days, stock[3]))
        up = ay.ay06("X", stock, index)
        self.assertFalse(flat["signal"].any())
        self.assertEqual(up["days"][up["buy"]].tolist(), days[-1:].tolist())
        self.assertEqual((up["last"][-1], up["index_last"][-1]), (1120, 1130))
        self.assertEqual((up["net"][-1], up["poz"][-1]), (-0.0005, 1))
        self.assertFalse(up["sell"].any())

    def test_missing_index_prevents_signal_for_50_observations(self):
        days, stock, index = example()
        # У индекса имеется 200 собственных дат в обоих случаях.
        for gap, expected in ((149, True), (150, False)):
            dates = np.r_[days[0] - np.timedelta64(1, "D"), np.delete(days, gap)]
            alt = bars(dates, np.r_[80., np.delete(index[3], gap)])
            result = ay.ay06("X", stock, alt)
            self.assertEqual(result["index_last"][gap], -1)
            self.assertEqual(result["signal"][-1], expected)

    def test_trend_uses_previous_market_day_if_next_stock_day_has_no_index(self):
        _, stock, index = example(1)
        # По правилу izvestnyj на дате 200 остаётся тренд даты 199 без полного окна.
        missing = ay.ay06("X", stock, tuple(x[:-1] for x in index))
        self.assertFalse(missing["signal"].any())
        self.assertTrue(ay.ay06("X", stock, index)["signal"][199])

    def test_trend_and_quiet_are_strict(self):
        days, stock, index = example()
        wide = bars(days, stock[3], width=1.0)
        self.assertFalse(ay.ay06("X", wide, index)["signal"].any())  # ATR = SMA(ATR)
        flat = bars(days, 120, width=stock[1] - stock[2])
        self.assertFalse(ay.ay06("X", flat, index)["signal"].any())  # C = SMA200
        weak = bars(days, np.r_[np.full(110, 150.), index[3][110:]])
        self.assertFalse(ay.ay06("X", stock, weak)["signal"].any())

    def test_cross_both_ways_and_equality_on_current_day_only(self):
        for side in (-1, 1):
            x = np.zeros(53)
            x[49:51] = [side * 49, side]
            x[51:53] = [-side, side * 2]
            _, cross = ay._bands(x)
            self.assertEqual(np.flatnonzero(cross).tolist(), [50, 52])
        self.assertFalse(ay._bands(np.ones(50))[0].any())


class Accounting(unittest.TestCase):
    def test_all_seven_day_flag_sequences_against_daily_steps(self):
        # 4^7 путей. Сравниваем интервалы с ежедневным учётом срока владения.
        for path in product(range(4), repeat=7):
            flags = np.asarray(path)
            signal, cross = (flags & 1) > 0, (flags & 2) > 0
            buy, sell, poz = ay._positions(signal, cross)
            age = 0
            for i in range(len(path)):
                exits = age > 0 and (cross[i] or age == 5)
                if exits:
                    age = 0
                enters = age == 0 and signal[i]
                if age or enters:
                    age += 1
                self.assertEqual((buy[i], sell[i], poz[i]), (enters, exits, int(age > 0)), path)

    def test_fifth_observation_and_two_fees_for_reentry(self):
        _, stock, index = example(6)
        result = ay.ay06("X", stock, index)
        self.assertEqual(np.flatnonzero(result["buy"]).tolist(), [199, 204])
        self.assertEqual(np.flatnonzero(result["sell"]).tolist(), [204])
        self.assertEqual(result["kom"][204], 0.001)
        self.assertEqual(result["poz"][199:].tolist(), [1] * 7)
        self.assertAlmostEqual(result["net"].sum(), -0.0015)

    def test_cross_exits_and_keeps_movement_on_sale(self):
        days, stock, index = example(3)
        changed = stock[3].copy()
        changed[-2:] = [121., 125.]
        stock = bars(days, changed, width=stock[1] - stock[2])
        result = ay.ay06("X", stock, index)
        self.assertEqual(np.flatnonzero(result["sell"]).tolist(), [201])
        self.assertEqual(result["poz"][-4:].tolist(), [1, 1, 0, 0])
        self.assertAlmostEqual(result["net"].sum(), log(121 / 120) - 0.001)

    def test_group_events_and_skip_both_edges(self):
        days = ["2015-05-12", "2015-05-14", "2015-05-15"]
        b = bars(days, [100, 90, 72])
        events = [("2015-05-11", 5), ("2015-05-12", 8), ("2015-05-13", 2),
                  ("2015-05-14", 18), ("2015-05-15", 2)]
        result = ay.ay06("X", b, b, events)
        np.testing.assert_allclose(result["factor"], [0.72, 0.8, 1], rtol=1e-15)
        np.testing.assert_allclose(result["close"], [72] * 3, rtol=1e-15)
        np.testing.assert_array_equal(result["gro"], np.zeros(3))
        for amount in (0, 100, np.inf, np.nan):
            with self.assertRaises(ValueError):
                ay.ay06("X", b, b, [(days[0], amount)])

    def test_payment_belongs_to_previous_position(self):
        days, stock, index = example(1)
        c = stock[3].copy()
        c[-1] = 118.8
        stock = bars(days, c, width=stock[1] - stock[2])
        result = ay.ay06("X", stock, index, [(days[199], 1.2)])
        self.assertTrue(result["buy"][199])
        self.assertEqual(result["gro"][199], 0)
        self.assertAlmostEqual(result["gro"][200], log1p(-0.01) + log1p(0.01))
        adjusted = log(result["close"][200] / result["close"][199]) + result["dv"][200]
        self.assertAlmostEqual(adjusted, result["gro"][200])


if __name__ == "__main__":
    unittest.main()

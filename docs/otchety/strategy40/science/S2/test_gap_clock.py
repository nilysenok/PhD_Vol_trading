"""Проверки только на вымышленном календаре, без экономических полей."""

import json
import unittest
from collections import Counter

import numpy as np
import pandas as pd

if __package__:
    from .gap_clock import timing
else:
    from gap_clock import timing


_DAYS = np.array(["2015-03-27", "2016-01-11", "2021-12-30"], dtype="M8[D]")
_EARLY = tuple(range(590, 690, 10)) + (840,)


def frame(rows):
    pairs = [(day, m) for day, slots in rows for m in slots]
    dt = np.asarray([d + np.timedelta64(m, "m") for d, m in pairs], "M8[ns]")
    labels = ["osnovnaya" if 590 <= m < 1140 else "other" for _, m in pairs]
    return pd.DataFrame(dict(datetime=dt, sessiya=labels))


def inputs(last=_EARLY):
    group = {str(j): frame([(_DAYS[0], _EARLY)]) for j in range(16)}
    group["Z"] = frame([(_DAYS[0], last)])
    return group


def summary(last):
    return timing(inputs(last), _DAYS[:1], [True])["active"]


class Coverage(unittest.TestCase):
    def test_only_clock_columns_and_unchanged_mask(self):
        class Guard:
            def __getitem__(self, key):
                if key not in ("datetime", "sessiya"):
                    raise AssertionError(key)
                return f[key]

        f = frame([(_DAYS[2], _EARLY), (_DAYS[1], (580, 1140)),
                   (_DAYS[0], (1140, 1130, 590)), (np.datetime64("2014-06-02"), (590,))])
        selected = np.array([False, False, True])
        result = timing(dict.fromkeys(inputs(), Guard()), _DAYS, selected)
        self.assertEqual(selected.tolist(), [False, False, True])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        full = result["all"]
        self.assertEqual((full["pairs"], full["days_no_bar"], full["ten_plus"]), (51, 1, 17))
        self.assertEqual(full["at_second"]["second"], {"10:00": 17, "18:50": 17})
        self.assertEqual(full["all_lengths_earliest"], {"11:20": 1, "17:30": 1, "17:40": 1})
        self.assertEqual(result["active"], summary(_EARLY))

    def test_no_active_dates(self):
        row = timing(inputs(), _DAYS[:1], [False])["active"]
        self.assertEqual(row["days"], 0)
        self.assertEqual(row["at_second"]["pairs"], 0)
        self.assertEqual(row["all_lengths_completed"], {})

    def test_bad_mask_and_dates(self):
        for days, use in [(_DAYS, [1, 0, 1]), (_DAYS, [True]), (_DAYS[::-1], [True] * 3),
                          (_DAYS[[0, 0]], [True] * 2), (_DAYS[:1] - 1, [False]),
                          (_DAYS[-1:] + 1, [False])]:
            with self.assertRaises(ValueError):
                timing(inputs(), days, use)
        with self.assertRaises(ValueError):
            timing({}, _DAYS, [True] * 3)

    def test_bad_panel(self):
        wrong = frame([(_DAYS[0], (590,))])
        wrong.loc[0, "sessiya"] = "other"
        for invalid in [wrong, frame([(_DAYS[0], (590, 590))]), frame([(_DAYS[0], (591,))]),
                        frame([(_DAYS[2] + 1, (1140,))]),
                        frame([(np.datetime64("2014-06-01"), (580,))])]:
            panel = inputs()
            panel["Z"] = invalid
            with self.assertRaises(ValueError):
                timing(panel, _DAYS, [True] * 3)


class Visibility(unittest.TestCase):
    def test_synchronous_firsts(self):
        row = summary(_EARLY)
        self.assertEqual(row["last_first_17"], {"09:50": 1})
        self.assertEqual(row["all_lengths_earliest"], {"11:20": 1})
        self.assertEqual(row["all_lengths_completed"], {"11:30": 1})
        self.assertEqual(row["tenth_minus_second_minutes"], {"80": 17})
        self.assertEqual(row["second_before_tenth"], 17)
        self.assertEqual(row["missing_1400"], 0)
        v = row["at_second_ten"]
        self.assertEqual((v["all17_before"], v["all17_same_slot"], v["all17_by"]), (17, 0, 17))
        self.assertEqual(v["days_every_all17_by"], 1)
        self.assertEqual(v["other_lengths_unknown"], {"16": 17})
        self.assertEqual(v["all_lengths_known"], 0)

    def test_first_equals_others_second(self):
        times = tuple(range(600, 700, 10))
        row = summary(times)
        v = row["at_second_ten"]
        self.assertEqual((v["all17_before"], v["all17_same_slot"], v["all17_by"]), (1, 16, 17))
        self.assertEqual(row["first_after_1000"], 0)
        self.assertEqual(row["missing_1400_ten_second_before"], 1)

    def test_late_tenth_and_counterfactual_short_day(self):
        times = tuple(range(630, 730, 10))
        long = summary(times)
        short = summary(times[:-1])
        self.assertEqual(long["last_first_17"], {"10:30": 1})
        self.assertEqual(long["first_after_1000"], 1)
        self.assertEqual(long["all_lengths_earliest"], {"12:00": 1})
        self.assertEqual(short["all_lengths_earliest"], {"19:00": 1})
        self.assertEqual(long["at_second"]["unseen_firsts"], {"0": 1, "1": 16})
        for row in (short, long):
            self.assertEqual(row["at_second"]["some_later_open"], 16)
        self.assertEqual(short["at_second"]["some_later_open_with_ten"], 0)
        self.assertEqual(long["at_second"]["some_later_open_with_ten"], 16)
        self.assertEqual(short["at_second_ten"]["days_every_later_open"], 1)
        self.assertEqual(long["at_second_ten"]["days_every_later_open"], 0)
        self.assertEqual(short["at_second_ten"]["days_some_all17_by"], 0)
        self.assertEqual(long["at_second_ten"]["days_some_all17_by"], 1)

    def test_no_first_and_one_first(self):
        missing = summary(())
        one = summary((720,))
        self.assertEqual(missing["last_first_17"], {})
        self.assertEqual(missing["last_first_observed"], {"09:50": 1})
        self.assertEqual(missing["missing_1400_present"], 0)
        self.assertEqual(missing["all_lengths_earliest"], {"17:30": 1})
        self.assertEqual(one["all_lengths_earliest"], {"17:40": 1})
        self.assertEqual(one["missing_1400_present"], 1)
        self.assertEqual(one["at_second"]["days_every_later_open"], 1)
        self.assertEqual(missing["at_second"]["days_some_later_open"], 0)
        self.assertEqual(missing["at_second"]["all17_by"], 0)
        self.assertEqual(missing["at_second"]["all_observed_by"], 16)

    def test_marks_after_deadline_and_known_short_day(self):
        row = summary(tuple(range(850, 950, 10)))
        self.assertEqual(row["missing_1400_ten"], 1)
        self.assertEqual(row["missing_1400_ten_second_before"], 0)
        self.assertEqual(row["at_second"]["other_lengths_unknown"], {"16": 16, "0": 1})
        short = summary((1120, 1130))
        self.assertEqual(short["at_second"]["all_lengths_known"], 1)
        self.assertEqual(short["at_second_ten"]["all_lengths_known"], 0)

    def test_all_ten_bar_counts_against_sequential_completion(self):
        rng = np.random.default_rng(59)
        slots = np.arange(590, 1140, 10)
        dates = _DAYS[0] + np.arange(56)
        values = [set(rng.choice(slots, k, replace=False)) for k in range(56)]
        panel = inputs()
        panel["Z"] = frame(zip(dates, values))
        row = timing(panel, dates, np.ones(56, bool))["all"]
        expected = Counter()
        for obs in values:
            count = 0
            for i, minute in enumerate(slots):
                count += minute in obs
                if count == 10 or count + 54 - i < 10:
                    h, m = divmod(minute + 10, 60)
                    expected[f"{h:02}:{m:02}"] += 1
                    break
        # У остальных 16 имён нет наблюдений после первой даты.
        solo = dict.fromkeys(panel, panel["Z"])
        clocks = timing(solo, dates, np.ones(56, bool))["all"]
        self.assertEqual(clocks["all_lengths_completed"], dict(expected))
        self.assertEqual(row["by_name"]["Z"]["ten_plus"], 46)


if __name__ == "__main__":
    unittest.main()

"""Artificial books for the S3 round 70 statistical contract."""

from dataclasses import replace
import json
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

import stats70 as stats


def calendar():
    first = pd.date_range("2015-01-01", "2021-12-01", freq="MS")
    dates = pd.DatetimeIndex(sorted(
        start + pd.Timedelta(days=shift) for start in first for shift in (4, 9, 14)
    ))
    row = np.ones(len(dates), dtype=bool)
    days = pd.date_range(dates[0], dates[-1], freq="D")
    return SimpleNamespace(ds=dates, row=row, m=SimpleNamespace(rate=pd.Series(0, index=days)))


def book(f, count, gross, commission=0):
    shape = (len(f.ds), len(stats.T))
    position, returns, costs = (np.zeros(shape) for _ in range(3))
    position[:, :count] = len(stats.T) / 3
    variation = np.resize([0.75, 1, 1.25], len(f.ds))[:, None]
    returns[:, :count] = variation * gross
    costs[:, :count] = commission
    return stats.M.Wide(
        dates=f.ds.to_numpy(dtype="datetime64[D]"), P=position, G=returns,
        C=costs.copy(), Ct=costs.copy(), E=np.zeros(shape),
        M=np.ones(shape, bool), scale=len(stats.T) / 3,
    )


def fixture():
    f = calendar()
    control = book(f, 1, 0.0005)
    candidate = book(f, 3, 0.002, 0.0004)
    books = {
        name: {scenario: (candidate if name in "ABC" else control)
               for scenario in stats.SCENARIOS}
        for name in stats.NAMES
    }
    return f, books


class SummaryTest(unittest.TestCase):
    def test_passing_books_controls_and_json(self):
        f, books = fixture()
        result = stats.summarize(f, books)
        self.assertEqual(list(result), ["A", "B", "C"])
        json.dumps(result, allow_nan=False)
        out = result["A"]
        self.assertTrue(out["passes_numeric"])
        self.assertEqual(out["fail"], [])
        self.assertEqual(out["insufficient"], [])
        self.assertEqual(out["daily_capital_peak"]["main"], 1)
        ctrl = out["controls"]["K0"]
        self.assertEqual(ctrl["coverage"]["h1"]["months"], 48)
        self.assertEqual(ctrl["coverage"]["h2"]["months"], 36)
        self.assertEqual(ctrl["coverage"]["h1"]["stocks"], 3)
        self.assertEqual(set(out["metrics"]["main"]["full"]), set(stats.METRICS))
        self.assertEqual(out["bootstrap"]["nonpositive"], 0)

    def test_fee_doubling_retains_source_book_and_changes_both_fee_bases(self):
        f, books = fixture()
        orig = books["A"]["main"]
        special = replace(orig, Ct=3 * orig.C)
        books["A"]["main"] = special
        stressed = stats._double_fee(special)
        self.assertIs(stressed.G, special.G)
        np.testing.assert_array_equal(stressed.C, 2 * special.C)
        np.testing.assert_array_equal(stressed.Ct, 2 * special.Ct)
        self.assertAlmostEqual(special.C[0, 0], 0.0004)
        self.assertAlmostEqual(special.Ct[0, 0], 0.0012)
        out = stats.summarize(f, books)["A"]
        delta = out["controls"]["K0"]["trading_delta_pp"]
        cost_pp = stats.PP * special.C.sum()
        self.assertAlmostEqual(delta["main"]["full"] - delta["main_double_fee"]["full"], cost_pp)
        self.assertLess(out["metrics"]["main_double_fee"]["full"]["ret"],
                        out["metrics"]["main"]["full"]["ret"])

    def test_stress_losses_and_k1_rejection_are_distinct(self):
        f, books = fixture()
        orig = books["A"]["main"]
        books["A"]["both"] = replace(orig, G=0.1 * orig.G)
        books["K1"]["main"] = replace(orig, G=2 * orig.G)
        result = stats.summarize(f, books)["A"]
        self.assertIn("K0_both_h1", result["fail"])
        self.assertIn("K1_trading_delta_h2", result["fail"])
        self.assertNotIn("K0_annual_return_h1", result["fail"])

    def test_missing_coverage_and_no_nonfinite_json(self):
        f, books = fixture()
        base = books["K0"]["main"]
        for scenario in stats.SCENARIOS:
            books["A"][scenario] = base
        result = stats.summarize(f, books)["A"]
        self.assertIn("K0_coverage_h1", result["insufficient"])
        self.assertEqual(result["bootstrap"]["empty"], 10000)
        self.assertIsNone(result["bootstrap"]["q5"])
        json.dumps(result, allow_nan=False)

    def test_contributions_reconcile_with_flat_fees_and_missing_exposure(self):
        f, _ = fixture()
        a, b = book(f, 0, 0), book(f, 0, 0)
        a.P[0, :2] = 1
        b.P[0, 1:3] = 1
        a.G[0, :4] = [1, 2, 0, 0]
        b.G[0, :4] = [0, 1, 4, 0]
        a.C[0, :4] = [0.2, 0.3, 0, 0.4]
        take = np.arange(len(f.ds)) == 0
        parts = stats._contribution(a, b, take)
        total = sum(v["delta_net_pp"] for v in parts.values() if isinstance(v, dict))
        self.assertAlmostEqual(total, stats.PP * (stats._net(a) - stats._net(b))[0].sum())
        self.assertAlmostEqual(parts["added_less_removed_pp"], stats.PP * (0.8 - 4))
        self.assertAlmostEqual(parts["flat"]["delta_fee_pp"], 0.4 * stats.PP)
        self.assertIsNone(stats._equal_exposure(a, b, ~take)["delta_pp"])

    def test_equal_exposure_scales_bigger_book_down(self):
        f, _ = fixture()
        a, b = book(f, 3, 0.002), book(f, 1, 0.001)
        out = stats._equal_exposure(a, b, f.row)
        self.assertAlmostEqual(out["candidate"], 3 * out["control"])
        self.assertAlmostEqual(out["delta_pp"], len(f.ds) * 0.001 * stats.PP)

    def test_year_and_ticker_exclusions_are_not_reweighted(self):
        f, books = fixture()
        out = stats.summarize(f, books)["A"]["controls"]["K0"]
        delta = stats._net(books["A"]["main"]) - stats._net(books["K0"]["main"])
        self.assertAlmostEqual(out["omit_year_pp"]["2019"],
                               delta[f.ds.year != 2019].sum() * stats.PP)
        self.assertAlmostEqual(out["omit_ticker_pp"][stats.T[0]],
                               delta[:, 1:].sum() * stats.PP)

    def test_close_sharpe_and_next_floor_use_distinct_books(self):
        f, books = fixture()
        a = books["A"]["next"]
        books["A"]["next"] = replace(a, G=-a.G)
        out = stats.summarize(f, books)["A"]
        self.assertGreater(out["metrics"]["close"]["full"]["sharpe"], 0)
        self.assertLess(out["metrics"]["next"]["full"]["sharpe"], 0)
        self.assertIn("next_sharpe", out["fail"])
        self.assertNotIn("close_sharpe_full", out["fail"])

    def test_timing_interaction(self):
        f, books = fixture()
        orig = books["A"]["main"]
        for scene, mult in (("entry", 1.1), ("exit", 1.2), ("both", 1.4)):
            books["A"][scene] = replace(orig, G=mult * orig.G)
        out = stats.summarize(f, books)["A"]["controls"]["K0"]["timing_delta_pp"]["full"]
        gross = orig.G.sum() * stats.PP
        self.assertAlmostEqual(out["entry_pp"], 0.1 * gross)
        self.assertAlmostEqual(out["exit_pp"], 0.2 * gross)
        self.assertAlmostEqual(out["both_pp"], 0.4 * gross)
        self.assertAlmostEqual(out["interaction_pp"], 0.1 * gross)

    def test_validation_rejects_misaligned_calendar_and_future(self):
        f, books = fixture()
        a = books["A"]["main"]
        books["A"]["main"] = replace(a, dates=np.roll(a.dates, 1))
        with self.assertRaisesRegex(ValueError, "date keys"):
            stats.summarize(f, books)
        f.ds = f.ds + pd.Timedelta(days=365)
        with self.assertRaisesRegex(ValueError, "development calendar"):
            stats.summarize(f, books)


class BootstrapTest(unittest.TestCase):
    def test_order_statistic_fifth_minimum_boundary(self):
        values = np.ones(10000)
        values[:4] = [0, -np.inf, -1, 0]
        passed = stats._bootstrap_limits(values)
        self.assertEqual((passed["q5"], passed["q167"]), (1, 1))
        self.assertEqual(passed["empty"], 1)
        values[4] = 0
        self.assertEqual(stats._bootstrap_limits(values)["q5"], 0)

    def test_resampling_excludes_unmarked_months_from_numerator(self):
        class ZeroStarts:
            def integers(self, n, size):
                self.n = n
                return np.zeros(size, dtype=int)

        rng = ZeroStarts()
        result = stats._resample_half(rng, {
            "series": [1, 999, 3] * 16,
            "affected": [True, False, True] * 16,
        })
        self.assertEqual(rng.n, 48)
        np.testing.assert_array_equal(result, np.full(10000, 2.0))

    def test_bootstrap_fixed_half_sizes_and_minimum(self):
        halves = {
            "h1": {"series": [2] * 48, "affected": [True] * 48},
            "h2": {"series": [3] * 36, "affected": [True] * 36},
        }
        got = stats._bootstrap(halves)
        self.assertEqual((got["q167"], got["q5"]), (2, 2))


if __name__ == "__main__":
    unittest.main()

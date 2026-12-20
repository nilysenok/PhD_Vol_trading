"""Acceptance checks derived independently from the written S5 oracle."""

import unittest
from copy import deepcopy
from fractions import Fraction

from peer05 import (BOOKS, InputError, contrast, depth_bucket, evaluate, oracle_results,
                    prefix_invariant, support)
from peer05_engine import linear_money, remove_best5
from peer05_fixtures import (DAY, NEXT, PAPERS, PRIOR, TARGET, artificial_failures, bar,
                             engine_cases, finance_cases, price, remove_bar, time_at)


SLOT_MATRIX = {
    # AI AD A BP B CM CQ C, zero is no purchase.
    "F01": (5, 6, 6, 5, 0, 5, 0, 0),
    "F02": (5, 6, 0, 5, 0, 5, 0, 0),
    "F03a": (0, 0, 0, 0, 0, 0, 0, 0),
    "F03b": (0, 0, 0, 0, 0, 0, 0, 0),
    "F04": (5, 6, 6, 5, 5, 5, 0, 0),
    "F04e": (5, 6, 6, 5, 0, 5, 0, 0),
    "F04p": (6, 7, 7, 6, 6, 6, 0, 0),
    "F05": (5, 6, 6, 5, 0, 5, 0, 0),
    "F05g": (0, 0, 0, 0, 0, 0, 0, 0),
    "F06": (6, 7, 7, 6, 0, 6, 6, 6),
    "F07s": (6, 7, 7, 6, 0, 6, 6, 0),
    "F07n": (6, 7, 7, 6, 0, 6, 0, 0),
    "F07m": (6, 7, 7, 6, 0, 0, 0, 0),
    "F07l": (6, 7, 7, 6, 0, 0, 0, 0),
    "F07t": (6, 7, 7, 6, 0, 6, 6, 0),
    "F07tl": (6, 7, 7, 6, 0, 0, 0, 0),
    "F08d": (5, 0, 0, 5, 0, 5, 0, 0),
    "F08u": (0, 0, 0, 0, 0, 0, 0, 0),
    "F08w": (11, 0, 0, 11, 0, 11, 0, 0),
    "F08c": (0, 0, 0, 0, 0, 0, 0, 0),
    "F09a": (5, 6, 6, 5, 0, 5, 0, 0),
    "F09b": (5, 6, 6, 5, 0, 5, 0, 0),
    "F09c": (5, 6, 6, 5, 0, 5, 0, 0),
    "F08e": (5, 6, 6, 5, 0, 5, 0, 0),
    "F08r": (5, 0, 0, 5, 0, 5, 0, 0),
    "F08f": (5, 0, 0, 5, 0, 5, 0, 0),
}


class PeerOracleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = engine_cases()
        cls.results = {name: evaluate(data) for name, data in cls.inputs.items()}

    def rows(self, case, book, name, paper=TARGET):
        return [row for row in self.results[case]["books"][book][name] if row["paper"] == paper]

    def test_exact_slot_matrix_in_both_day_layers(self):
        for case, expected in SLOT_MATRIX.items():
            for book, slot in zip(BOOKS[:8], expected):
                for actual_book in (book, "E_" + book):
                    with self.subTest(case=case, book=actual_book):
                        buys = [row["slot"] for row in self.rows(case, actual_book, "ledger")
                                if row["hand"] == "BUY"]
                        self.assertEqual(buys, [slot] if slot else [])
            self.assertFalse(self.rows(case, "E_REF", "ledger"))

    def test_expiry_and_missing_confirmation_are_distinct(self):
        for book in ("AI", "BP", "CM"):
            self.assertEqual(self.rows("F03a", book, "orders")[0]["status"], "MISSING_OPEN")
        for book in ("AD", "A"):
            self.assertFalse(self.rows("F03a", book, "orders"))
        self.assertEqual(self.rows("F08d", "A", "orders")[0]["status"], "DIV")
        expected = {"F08r": "CAPACITY_RESERVE", "F08f": "CAPACITY_CASH"}
        for case, reason in expected.items():
            order = self.rows(case, "A", "orders")[0]
            self.assertEqual(order["status"], reason)
            self.assertTrue(order["capacity_reserve"])
            self.assertEqual(order["capacity_cash"], case == "F08f")
            self.assertFalse(self.rows(case, "A", "ledger"))

    def test_market_order_and_phase(self):
        def event(output, book, paper=TARGET):
            return next(row for row in output["events"] if row["book"] == book
                        and row["paper"] == paper and row["date"] == DAY)
        self.assertEqual(event(self.results["F06"], "C")["market_order"], "EARLIER")
        non_target = event(self.results["F06"], "C", PAPERS[1])
        self.assertEqual(non_target["market"], Fraction("1.009375"))
        self.assertEqual(non_target["market_order"], "SIMULTANEOUS")
        self.assertEqual(event(self.results["F07t"], "C")["outcome"], "SIMULTANEOUS")
        self.assertEqual(event(self.results["F07tl"], "C")["outcome"], "MISSING_MARKET")
        changed = deepcopy(self.inputs["F06"])
        price(changed, 1, 99)
        self.assertEqual(event(evaluate(changed), "C"), event(self.results["F06"], "C"))
        changed = deepcopy(self.inputs["F07t"])
        changed["bars"].reverse()
        self.assertEqual(evaluate(changed), self.results["F07t"])

    def test_exit_and_mark(self):
        for case, date, slot, forced in (("F09a", DAY, 14, False), ("F09b", NEXT, 1, True)):
            campaign, = self.rows(case, "A", "campaigns")
            self.assertEqual((campaign["exit_date"], campaign["exit_slot"]), (date, slot))
            self.assertTrue(campaign["late_exit"])
            self.assertEqual(campaign["forced_overnight"], forced)
            self.assertEqual(campaign["net"], Fraction("1.897"))
        campaign, = self.rows("F09c", "A", "campaigns")
        self.assertTrue(campaign["censored"])
        self.assertEqual(campaign["fee"], Fraction("0.051"))
        self.assertEqual(campaign["net"], Fraction("-2.051"))
        self.assertEqual([r["hand"] for r in self.rows("F09c", "A", "ledger")], ["BUY"])

    def test_evening_priority_and_no_retroactive_right(self):
        expected = {
            "F10a": [("DAY", 6, 13)],
            "F10b": [("DAY", 6, 13), ("EVENING", 14, 1)],
            "F10c": [("DAY", 6, 13)],
            "F10d": [("EVENING", 6, 1)],
            "F10e": [("EVENING", 7, 1)],
            "F10f": [("EVENING", 7, 1)],
            "F10r": [("EVENING", 7, 1)],
        }
        for case, campaigns in expected.items():
            with self.subTest(case=case):
                by_time = self.rows(case, "E_A", "campaigns")
                self.assertEqual([(row["kind"], (row["entry_ts"] - time_at(DAY, 1)) // 600 + 1,
                                   row["exit_slot"]) for row in by_time], campaigns)
                self.assertEqual(len(self.rows(case, "E_REF", "campaigns")), 1)
                self.assertGreaterEqual(min(row["cash"] for row in self.rows(case, "E_A", "ledger")), 0)
        self.assertEqual([row["status"] for row in self.rows("F10f", "E_A", "orders")],
                         ["DIV", "FILLED"])
        self.assertIn("RESERVED", [row["status"] for row in self.rows("F10r", "E_A", "decisions")])
        self.assertIn("OCCUPIED", [row["status"] for row in self.rows("F10c", "E_A", "decisions")])

    def test_manual_money(self):
        self.assertEqual(self.rows("F01", "AI", "campaigns")[0]["net"], Fraction("3.897"))
        self.assertEqual(self.rows("F01", "A", "campaigns")[0]["net"], Fraction("2.8965"))
        self.assertEqual(self.rows("F04", "B", "campaigns")[0]["net"], Fraction("0.8965"))
        self.assertEqual(linear_money(1, 100, 104, 1, "0.50")["X"], Fraction("4.398"))
        self.assertEqual(linear_money(1, 100, 104, 0, "0.50")["net"], Fraction("3.898"))
        self.assertEqual(linear_money(1, "101.0505", "104.9475")["net"], Fraction("3.794001"))
        self.assertEqual(linear_money(1, 102, 105)["net"], Fraction("2.8965"))

    def test_w5_conventions(self):
        expected = {"W00": ([], "7"), "W20": (["j20"], "20.25"),
                    "W50": (["j1", "j2"], "15.54"), "WO": (["j1"], "0"),
                    "Wmulti": (["j50", "j49"], "1176")}
        for name, (campaigns, days) in finance_cases().items():
            unchanged = campaigns.copy(), days.copy()
            selected, reduced = remove_best5(campaigns, days)
            ids, total = expected[name]
            self.assertEqual([row["id"] for row in selected], ids)
            self.assertEqual(sum(reduced.values()), Fraction(total))
            self.assertEqual((campaigns, days), unchanged)
            if name == "WO":
                self.assertEqual((reduced[TARGET, DAY], reduced[TARGET, NEXT]), (1, -1))
            if name == "W20":
                self.assertEqual(reduced[PAPERS[9], NEXT], Fraction("1.25"))

    def test_coverage_and_strata(self):
        rows = [(date, paper) for date in range(20) for paper in PAPERS[:5]]
        enough = support(rows)
        dates = support([(d, p) for d, p in rows if d < 19])
        papers = support([(d, p) for d, p in rows if p != PAPERS[4]])
        self.assertEqual(support([(DAY, p) for p in PAPERS])["dates"], 1)
        self.assertTrue(enough["sufficient"])
        self.assertFalse(dates["sufficient"])
        self.assertFalse(papers["sufficient"])
        self.assertEqual(contrast([enough, dates], [2, 0]), "INSUFFICIENT")
        self.assertEqual(contrast([enough, enough], [2, 0]), "REJECT")
        self.assertEqual([depth_bucket(x) for x in (0, 25, "25.01", 50, "50.01", 100, "100.01")],
                         [None, 1, 2, 2, 3, 3, 4])

    def test_validation(self):
        for name, case in artificial_failures().items():
            with self.subTest(case=name), self.assertRaises(InputError):
                evaluate(case)
        data = deepcopy(self.inputs["F04"])
        remove_bar(data, 2, date=PRIOR)
        data["previous_session"][0]["complete"] = False
        events = evaluate(data)["events"]
        pivot = [row for row in events if row["paper"] == TARGET and row["book"] in ("BP", "B")]
        self.assertEqual([row["outcome"] for row in pivot], ["MISSING_PREVIOUS_SESSION"] * 2)

    def test_independent_projection(self):
        result = oracle_results()
        self.assertTrue(result["F11"])
        self.assertEqual(result["F03a"], [])
        self.assertEqual(result["F12"]["net_cash"], 4.898)
        self.assertTrue(all(value == "ERROR" for value in result["invalid_inputs"].values()))
        self.assertTrue(prefix_invariant(self.inputs["F07t"], time_at(DAY, 5),
                                         self.results["F07t"]))


if __name__ == "__main__":
    unittest.main()

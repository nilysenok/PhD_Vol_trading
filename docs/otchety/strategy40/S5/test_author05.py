"""Manual independent assertions for S5 synthetic rounds and their invariants."""

from copy import deepcopy
from fractions import Fraction
import unittest

from author05 import oracle_results, prefix_equal, run_case
from author05_engine import BOOKS, DAY_BOOKS
from author05_finance import tail_reduced
from author05_fixtures import D, Q, X, inputs, stamp


def operations(out, name, paper=X):
    return [(r["date"], r["slot"], r["direction"]) for r in out["ledger"]
            if r["book"] == name and r["paper"] == paper]


class ArtificialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = oracle_results()

    def test_matrix_daily_and_shared_books_without_evening(self):
        expected = {
            "F01": "5 6 6 5 - 5 - -", "F02": "5 6 - 5 - 5 - -",
            "F03a": "- - - - - - - -", "F03b": "- - - - - - - -",
            "F04": "5 6 6 5 5 5 - -", "F04e": "5 6 6 5 - 5 - -",
            "F04p": "6 7 7 6 6 6 - -", "F05": "5 6 6 5 - 5 - -",
            "F05g": "- - - - - - - -", "F06": "6 7 7 6 - 6 6 6",
            "F07s": "6 7 7 6 - 6 6 -", "F07n": "6 7 7 6 - 6 - -",
            "F07m": "6 7 7 6 - - - -", "F07l": "6 7 7 6 - - - -",
            "F07t": "6 7 7 6 - 6 6 -", "F08d": "5 - - 5 - 5 - -",
            "F08u": "- - - - - - - -", "F08w": "11 - - 11 - 11 - -",
            "F08c": "- - - - - - - -", "F09a": "5 6 6 5 - 5 - -",
            "F09b": "5 6 6 5 - 5 - -", "F09c": "5 6 6 5 - 5 - -",
            "F08e": "5 6 6 5 - 5 - -", "F08r": "5 - - 5 - 5 - -",
            "F08f": "5 - - 5 - 5 - -",
        }
        for case, values in expected.items():
            with self.subTest(case=case):
                out = run_case(inputs(case))
                selected = []
                for book, wanted in zip(DAY_BOOKS, values.split()):
                    for name in (book, "E_" + book):
                        bought = [slot for day, slot, side in operations(out, name)
                                  if day == D and side == "BUY"]
                        self.assertEqual(bought, [] if wanted == "-" else [int(wanted)])
                        if bought:
                            selected.append(name)
                self.assertEqual(self.result[case], sorted(selected))
                self.assertFalse(operations(out, "E_REF"))
                self.assertEqual({row["book"] for row in out["checks"]}, set(BOOKS))

    def test_evening_phases_and_reserved_slot(self):
        expected_a = {
            "F10a": [6], "F10b": [6, 14], "F10c": [6], "F10d": [6],
            "F10e": [7], "F10f": [7], "F10early": [7],
        }
        expected_ref = {"F10a": 8, "F10b": 14, "F10c": 14, "F10d": 6,
                        "F10e": 7, "F10f": 7, "F10early": 7}
        for case, slots in expected_a.items():
            out = run_case(inputs(case))
            bought = [(row["slot"], row["order_id"]) for row in out["ledger"]
                      if row["paper"] == X and row["book"] == "E_A" and row["direction"] == "BUY"]
            self.assertEqual([slot for slot, order in bought], slots)
            if case in ("F10d", "F10e", "F10f", "F10early"):
                order = next(row for row in out["orders"] if row["order_id"] == bought[0][1])
                self.assertEqual(order["route"], "EVENING")
            self.assertEqual(operations(out, "E_REF"),
                             [(D, expected_ref[case], "BUY"), (Q, 1, "SELL")])

    def test_order_absence_is_not_an_expired_order(self):
        out = run_case(inputs("F03a"))
        for book in ("AI", "BP", "CM"):
            order = next(row for row in out["orders"] if row["book"] == book and row["paper"] == X)
            self.assertEqual((order["status"], order["reason"]), ("EXPIRED", "MISSING_OPEN"))
        self.assertFalse(any(row["paper"] == X and row["book"] in ("AD", "A")
                             for row in out["orders"]))

    def test_exact_reserve_and_prices(self):
        ex = run_case(inputs("F08e"))
        ai = [row for row in ex["ledger"] if row["paper"] == X and row["book"] == "A"]
        self.assertEqual(ai[0]["cash"], Fraction("94.9475"))
        for case, reason in (("F08r", "CAPACITY_RESERVE"), ("F08f", "CAPACITY_CASH")):
            out = run_case(inputs(case))
            order = next(row for row in out["orders"] if row["paper"] == X and row["book"] == "A")
            self.assertEqual(order["reason"], reason)
            last = [row for row in out["positions"] if row["paper"] == X and row["book"] == "A"][-1]
            self.assertEqual((last["q"], last["reserved"]), (0, 0))

    def test_censor_late_cash_and_w5(self):
        r = self.result
        self.assertEqual(r["F09a_A_status"], ["LATE_EXIT"])
        self.assertEqual(r["F09b_A_status"], ["LATE_EXIT", "FORCED_OVERNIGHT"])
        self.assertEqual(r["F09c_A_status"], ["CENSORED"])
        self.assertEqual(r["F09c_A_net"], -2.051)
        self.assertEqual(r["F09c_A_fees"], 0.051)
        self.assertEqual(r["F12_net"], 4.898)
        self.assertEqual(r["F12_X_no_right"], 3.398)
        self.assertEqual(r["stress_price_F01_AI_net"], 3.794001)
        self.assertEqual(r["stress_time_F01_AI_net"], 2.8965)
        self.assertEqual((r["W00"], r["W00_net"]), ([], 7.0))
        self.assertEqual((r["W20"], r["W20_net"]), (["j20"], 20.25))
        self.assertEqual((r["W50"], r["W50_net"]), (["j1", "j2"], 15.54))
        self.assertEqual((r["WO_day1_net"], r["WO_day2_net"]), (1, -1))
        self.assertTrue(r["money_reconciles"])

    def test_w5_keeps_original_and_sums_several_deductions_in_one_day(self):
        rows = [dict(paper=X, date=D, net=6, exposure=7)]
        campaigns = [dict(date=D, paper=X, entry=i, net=2 if i < 2 else 0) for i in range(50)]
        baseline = deepcopy((rows, campaigns))
        selected, reduced = tail_reduced(campaigns, rows)
        self.assertEqual([row["entry"] for row in selected], [0, 1])
        self.assertEqual((reduced[0]["net"], reduced[0]["exposure"]), (2, 7))
        self.assertEqual((rows, campaigns), baseline)

    def test_market_universe_boundaries_and_negative_cases(self):
        r = self.result
        for key in ("F11_prefix", "F07t_equal_phase", "F06_own_excluded"):
            self.assertTrue(r[key])
        for kind in ("price", "delete", "delay", "dividend", "permission", "restore"):
            self.assertTrue(r[f"F11_future_{kind}"])
        other = run_case(inputs("F06"))
        self.assertEqual(operations(other, "CQ", "X02")[0], (D, 5, "BUY"))
        self.assertFalse(operations(other, "C", "X02"))
        self.assertEqual(r["F07tlate"], r["F07l"])
        self.assertEqual(r["F07t"], r["F07s"])
        reasons = [value for key, value in r.items() if key.startswith("invalid_")]
        self.assertEqual(len(reasons), 10)
        self.assertTrue(all(reasons))
        self.assertEqual(r["support_19_5"], "INSUFFICIENT")
        self.assertEqual(r["support_20_4"], "INSUFFICIENT")
        self.assertEqual(r["support_20_5"], "REJECT")
        self.assertEqual(r["stratum_100.01"], ">100")
        self.assertEqual(r["maxT_positive_example"], [1 / 128] * 3)

    def test_partial_previous_does_not_invalidate_local_policy(self):
        data = inputs("F01")
        data["bars"] = [row for row in data["bars"]
                        if (row["date"], row["paper"], row["slot"]) != ("2016-03-14", X, 3)]
        next(row for row in data["previous_session"] if row["paper"] == X)["complete"] = False
        out = run_case(data)
        self.assertTrue(operations(out, "AI"))
        self.assertFalse(operations(out, "BP"))

    def test_phase_prefixes_at_signal_and_sale(self):
        case = inputs("F10c")
        for moment in (stamp(5), stamp(6), stamp(13)):
            for phase in range(1, 5):
                self.assertTrue(prefix_equal(case, (moment, phase)))


if __name__ == "__main__":
    unittest.main()

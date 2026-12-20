"""Artificial S5 input tables derived from the agreed text."""

from copy import deepcopy
from fractions import Fraction
import hashlib
import json

from author05_engine import PAPERS


P, D, Q = "2016-03-14", "2016-03-15", "2016-03-16"
DAY_OFFSET = {P: 0, D: 86400, Q: 172800}
X = PAPERS[0]
FIXTURES = (
    "F01", "F02", "F03a", "F03b", "F04", "F04e", "F04p", "F05", "F05g",
    "F06", "F07s", "F07n", "F07m", "F07l", "F07t",
    "F08d", "F08u", "F08w", "F08c", "F09a", "F09b", "F09c",
    "F08e", "F08r", "F08f", "F10a", "F10b", "F10c", "F10d", "F10e", "F10f",
)


def stamp(slot, day=D):
    return DAY_OFFSET[day] + 36000 + (slot - 1) * 600


def _calendar(day, count):
    for slot in range(1, count + 1):
        yield dict(date=day, slot=slot, open_ts=stamp(slot, day),
                   close_ts=stamp(slot + 1, day), allowed=day != P,
                   phase=("close", "decision", "sale", "buy"))


def _bar(day, paper, slot):
    return dict(date=day, paper=paper, slot=slot, O="100.00", H="100.00",
                L="100.00", C="100.00", open_ts=stamp(slot, day),
                close_available_ts=stamp(slot + 1, day), multiplicity=1)


class Fixture:
    def __init__(self):
        self.calendar = {}
        self.bars = {}
        self.permissions = []
        self.evening = []
        self.limits = {paper: dict(paper=paper, cash="200", q="1", reserve="110",
                                   occupied="0") for paper in PAPERS}
        self.resize(P, 13)
        self.resize(D, 13)
        for paper in PAPERS:
            self.price(1, L=90, H=110, paper=paper, day=P)

    def resize(self, day, count):
        removed = [key for key in self.calendar if key[0] == day and key[1] > count]
        for key in removed:
            del self.calendar[key]
            for paper in PAPERS:
                self.bars.pop((day, paper, key[1]), None)
        for row in _calendar(day, count):
            key = row["date"], row["slot"]
            if key not in self.calendar:
                self.calendar[key] = row
                for paper in PAPERS:
                    self.bars[day, paper, row["slot"]] = _bar(day, paper, row["slot"])

    def price(self, slot, C=100, *, O=None, L=None, H=None, paper=X, day=D):
        O = C if O is None else O
        L = min(O, C) if L is None else L
        H = max(O, C) if H is None else H
        self.bars[day, paper, slot].update(O=str(O), H=str(H), L=str(L), C=str(C))

    def remove(self, slot, paper=X):
        del self.bars[D, paper, slot]

    def delay(self, slot, available, paper=X):
        self.bars[D, paper, slot]["close_available_ts"] = available

    def close_many(self, values, paper=X):
        for slot, price in values.items():
            self.price(slot, price, paper=paper)

    def evening_event(self, moment, target, n=1):
        self.evening.append(dict(
            evening_id=f"EV{n}", paper=X, date=D, decision_available_ts=moment,
            execution=stamp(target), right_edge=stamp(target), q="1",
            exit_at=stamp(1, Q),
        ))

    def deny(self, slot):
        self.permissions.append(dict(paper=X, open_ts=stamp(slot), available_ts=stamp(slot),
                                     allowed=False, reason="DENIED"))

    def tables(self, case):
        prior = []
        for paper in PAPERS:
            for day, previous in ((D, P), (Q, D)):
                if (day, 1) not in self.calendar:
                    continue
                bars = [v for k, v in self.bars.items() if k[:2] == (previous, paper)]
                planned = sum(key[0] == previous for key in self.calendar)
                row = dict(date=day, paper=paper, previous_date=previous, complete=len(bars) == planned)
                if row["complete"]:
                    last = max(bars, key=lambda bar: bar["slot"])
                    row.update(H=str(max(Fraction(b["H"]) for b in bars)),
                               L=str(min(Fraction(b["L"]) for b in bars)),
                               C=last["C"], available_ts=max(b["close_available_ts"] for b in bars))
                prior.append(row)
        data = dict(
            cases=[dict(case=case, variant="base", type="ENGINE", provenance="synthetic",
                        rights_start=stamp(1), right_edge=max(x["close_ts"] for x in self.calendar.values()))],
            calendar=list(self.calendar.values()), bars=list(self.bars.values()),
            previous_session=prior, units=[
                dict(paper=paper, effective_ts=0, price_factor="1", cash_factor="1", step="0.01")
                for paper in PAPERS
            ],
            permissions=self.permissions, rates=[], dividends=[],
            evening=self.evening, limits=list(self.limits.values()),
        )
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        data["cases"][0]["sha256"] = hashlib.sha256(canonical).hexdigest()
        return deepcopy(data)


def inputs(case):
    fx = Fixture()
    if case in {"F01", "F02", "F03a", "F03b", "F08d", "F08c", "F09a", "F09b",
                "F09c", "F08e", "F08r", "F08f", "F10a", "F10b", "F10c", "F10d",
                "F10e", "F10f", "F10early"}:
        fx.close_many({4: 101, 5: 101, 6: 102, 13: 105})
    if case == "F02":
        fx.price(5, 102, O=101, L=100)
        fx.price(7, 106)
    if case in ("F03a", "F03b"):
        fx.remove(5 if case == "F03a" else 4)
    if case in ("F04", "F04e", "F04p", "F05", "F05g"):
        fx.close_many({1: 89, 2: 95, 4: 101, 5: 103, 6: 102, 13: 104})
        if case == "F04e":
            fx.price(1, 90)
        if case == "F04p":
            fx.price(4, 100)
            fx.price(5, 101, O=103)
            fx.price(7, 102)
        if case in ("F05", "F05g"):
            fx.price(1, 91, O=89)
        if case == "F05g":
            fx.remove(2)
    if case in ("F06", "F06exclude", "F07s", "F07n", "F07m", "F07l", "F07t", "F07tlate"):
        fx.close_many({5: 101, 6: 102, 7: 103})
        for paper in PAPERS[1:]:
            fx.close_many({4: 100 if case in ("F07s", "F07n") else 101,
                           5: 100 if case == "F07n" else 102}, paper)
        if case == "F06exclude":
            fx.price(1, 99)
        if case == "F07m":
            fx.remove(5, PAPERS[1])
        if case == "F07l":
            fx.delay(5, stamp(6) + 1, PAPERS[1])
        if case in ("F07t", "F07tlate"):
            fx.delay(4, stamp(6) + (case == "F07tlate"), PAPERS[1])
    if case in ("F08d", "F10e", "F10f"):
        fx.deny(6)
    if case == "F08u":
        fx.price(3, 101)
    if case == "F08w":
        fx.close_many({10: 101, 11: 102})
    if case == "F08c":
        fx.resize(D, 12)
    if case in ("F09a", "F09b", "F09c"):
        fx.remove(13)
        if case == "F09a":
            fx.resize(D, 14)
            fx.price(14, 104)
        if case == "F09b":
            fx.resize(Q, 1)
            fx.price(1, 104, day=Q)
    if case in ("F08e", "F08r", "F08f"):
        fx.price(6, 105)
        fx.limits[X]["reserve"] = "105.05" if case == "F08r" else "105.0525"
        if case == "F08f":
            fx.limits[X]["cash"] = "105.05"
    if case.startswith("F10"):
        fx.resize(D, 16)
        fx.resize(Q, 1)
        fx.close_many({14: 104, 15: 103, 16: 103})
        fx.price(1, 104, day=Q)
        moment, target = {
            "F10a": (stamp(8), 8),
            "F10b": (stamp(13) + 1, 14),
            "F10c": (stamp(13), 14),
            "F10d": (stamp(6), 6),
            "F10e": (stamp(6), 7),
            "F10f": (stamp(6) + 1, 7),
            "F10early": (stamp(6) - 1, 7),
        }[case]
        fx.evening_event(moment, target)
        if case == "F10e":
            fx.evening_event(stamp(7) + 1, 8, 2)
    return fx.tables(case)

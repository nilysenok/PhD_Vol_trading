"""Независимые свидетели С5‑07 по четырём проектам 2c1c7609e и NOTES07 в 65cb2c9c3.

Только синтетические OHLC. Две среды одного месяца на общей шкале времени.
Проверяем исходные события и различимость, без расчёта доходности книг.
"""
from bisect import bisect_left
from calendar import monthrange
from collections import Counter, defaultdict, namedtuple
from datetime import date, timedelta
from fractions import Fraction as F
from itertools import product
from math import exp, log, nextafter
import unittest


DAY = timedelta(days=1)
FLAT = (97, 97, 97, 97)
CORE = {i: FLAT for i in range(1, 48)}
Levels = namedtuple("Levels", "U P J W T M Wr Tr Mr w m")
# W, Hf, c1…6
WEEK = [(102, 105, 101, 99, 99, 103, 103, 103), (105, 101, 99, 99, 99, 103, 103, 103),
        (98, 101, 97, 97, 97, 99, 99, 99), (98, 101, 99, 97, 97, 103, 103, 103),
        (102, 101, 99, 99, 99, 103, 102, 103), (102, 101, 99, 99, 99, 103, 103, 102)]
# D, Z, D', P, c1…3. Все дробные входы кратны четверти.
PIVOT = [(94, 99, 95.5, 99.75, 98, 99.5, 99.5), (95.5, 99.75, 94, 99, 98, 99.5, 99.5),
         (94, 99, 95.5, 99.75, 98, 99.5, 99), (94, 99, 95.5, 99.75, 99.5, 99.5, 99.5),
         (94, 99, 95.5, 99.75, 98, 99, 99), (96, 100, 96, 100, 98, 99.5, 99.5)]
# M, Hf, c4, c5, c6 первой среды
MONTH = [(102, 104, 101, 101, 103), (104, 102, 101, 101, 103),
         (102, 101, 103, 103, 103), (102, 101, 103, 103, 102), (100, 101, 101, 101, 103)]
WITNESS = {tag: (left, right) for labels, left, right in (
    ("A_J A_N", 1, 5), ("A_F", 1, 6), ("A_Q A_H A_R A_2", 1, 2), ("A_L", 3, 4),
    ("B_Q B_T", 7, 11), ("B_R B_2", 7, 8), ("B_I", 7, 10), ("B_H", 7, 9),
    ("C_Q C_F C_R C_2 C_L", 13, 14), ("C_K", 15, 16)) for tag in labels.split()}


def month_days(y, m):
    days = [date(y, m, d) for d in range(1, monthrange(y, m)[1] + 1)]
    return [d for d in days if d.weekday() < 5][:(31 if m % 2 else 20)]


def panel():
    days = [d for year in range(2014, 2022) for m in range(1, 13) for d in month_days(year, m)]
    tape = [dict.fromkeys(days, CORE) for _ in range(17)]
    selected = {}
    for year, m in product(range(2015, 2022), range(1, 13, 2)):
        first = next(d for d in month_days(year, m) if d.day >= 10 and d.weekday() == 2)
        prev = date(year, m, 1) - DAY
        for base, size in [(0, 6), (6, 6), (12, 5)]:
            for pos in range(size):
                name = (base + pos + 6 * (year - 2015)) % 17
                row = base + 1 + (pos + m // 2) % size
                if row >= 13:
                    prior = month_days(prev.year, prev.month)[0]
                    tape[name][prior] = {**CORE, 20: (97, MONTH[row-13][0], 97, 97)}
                for second in (False, True):
                    d = first + 14 * second * DAY
                    selected[d, name] = (row, second)
                    paint(tape[name], d, row, second)
    return days, tape, selected


def paint(tape, d, row, second):
    def bar(offset, high, low=97, last=97):
        day = d - offset * DAY
        assert tape[day] is CORE
        tape[day] = {**CORE, 20: (97, high, low, 97), 47: (97, max(last, 97), 97, last)}
    p = 99
    if row <= 6:
        w, hf, *c = WEEK[row - 1]
        bar(9, w)
        bar(2, hf)
    elif row <= 12:
        low, z, dr, p, *early = PIVOT[row - 7]
        bar(9, 97, low)
        bar(5, 104, 96 if row == 12 else 95.5, z)
        bar(2, 101, dr)
        c = early + [103] * 3
    else:
        _, hf, *late = MONTH[row - 13]
        bar(9, 101)
        bar(2, hf)
        c = [99] * 3 + late
        if row == 14 and second:
            c[-1] = 103.5
    bar(1, 100, last=p)
    assert tape[d] is CORE
    tape[d] = CORE.copy()
    for i, (o, close) in enumerate(zip([97] + c, c), 1):
        tape[d][i] = (o, max(o, close), min(o, close), close)


def levels(d, dates, own, full=False):
    past = dates[:bisect_left(dates, d)]
    mon = d - d.weekday() * DAY
    month = d.replace(day=1)
    prev = (month - DAY).replace(day=1)
    week = [x for x in past if mon - 7 * DAY <= x < mon]
    last = [x for x in past if prev <= x < month]
    if not week or not last or len(past) < 2:
        return None
    f, e = past[-2:]
    if sorted(x for x in own if x < d and own[x])[-2:] != [f, e]:
        return None
    rolling, trailing = past[-len(week):], past[-len(last):]
    for x in set(week + last + rolling + trailing + [f, e]):
        count = len(CORE.keys() & own.get(x, {}).keys())
        if not count or (count < 47 and (full or x in (f, e))):
            return None

    def summary(window):
        bars = [b for x in window for _, b in sorted(own[x].items())]
        high, low = max(b[1] for b in bars), min(b[2] for b in bars)
        return high, low, bars[-1][3], F(high + low + bars[-1][3]) / 3

    u, l, p, _ = summary([e])
    if u <= l:
        return None
    w, _, _, t = summary(week)
    wr, _, _, tr = summary(rolling)
    return Levels(u, p, max(u, summary([f])[0]), w, t, summary(last)[0],
                  wr, tr, summary(trailing)[0], len(week), len(last))


def decide(h, c, opening=97):
    """Индексы закрытий с единицы. Отсутствие прохода обозначено 7."""
    u, p, z, w, t, m, wr, tr, mr, _, _ = h
    c = [None] + list(c)
    first = lambda x, start=1: next((i for i in range(start, 7) if c[i] > x), 7)
    j, a, r = first(u), first(w), first(t, 2)

    def held(x):
        k = first(x)
        return opening <= x and k <= 5 and min(c[k+1], c[6]) > x

    q = held(u)
    back = lambda x: q and c[1] <= x and first(x, 2) < j
    s = dict(Q=q, A=held(w), AJ=opening <= w and a <= 5, AR=held(wr), A2=held(z),
             B=back(t), BY=q and c[1] <= t < u, BR=back(tr), B2=back(p),
             C=q and c[6] > m, CR=q and c[6] > mr, C2=q and c[6] > z)
    sides = {}

    def record(label, eligible, side, index=j):
        if eligible:
            sides[label] = (int(side), index)

    record("A_J", s["AJ"], s["A"], a)
    if s["AJ"] and a <= 4:
        record("A_N", c[6] > w, c[a+1] > w, a)
        record("A_F", c[a+1] > w, c[6] > w, a)
    for label, other, x in [("A_Q", "Q", u), ("A_R", "AR", wr), ("A_2", "A2", z)]:
        if w != x and opening <= min(w, x) and (other != "A2" or z > u):
            record(label, s["A"] != s[other], s["A"], a if s["A"] else first(x))
    if "A_Q" in sides:
        sides["A_H" if w > u else "A_L"] = sides["A_Q"]
    if q:
        record("B_Q", True, s["B"])
        record("B_T", j >= 3 and s["BY"], r < j)
        if j >= 3:
            v = max(c[2:j])
            record("B_I", t < u and v > t, c[1] <= t)
            record("B_H", s["B"] and r <= j-2, all(x > t for x in c[r+1:j]))
            for label, other, x in [("B_R", "BR", tr), ("B_2", "B2", p)]:
                if c[1] <= min(t, x) and max(t, x) < u:
                    assert (s["B"] != s[other]) == (min(t, x) < v <= max(t, x))
                    record(label, s["B"] != s[other], s["B"])
        record("C_Q", m > u, s["C"])
        record("C_F", m > u and j <= 4 and c[j] <= m, s["C"])
        record("C_L", m > u and j <= 4 and max(c[j], c[j+1]) <= m, s["C"])
        record("C_K", m > u and c[j] > m, s["C"])
        for label, other, x in [("C_R", "CR", mr), ("C_2", "C2", z)]:
            if min(m, x) > u:
                assert (s["C"] != s[other]) == (min(m, x) < c[6] <= max(m, x))
                record(label, s["C"] != s[other], s["C"])
    return s, sides


def support(rows, omit_year=None, omit_name=None):
    cells = defaultdict(lambda: [[], []])
    for d, name, j, span, side in rows:
        if d.year != omit_year and name != omit_name:
            cells[d.year, name, j, False, span][side].append(d)
    dates, names, weight = [set(), set()], set(), 0
    for (_, name, _, _, _), groups in cells.items():
        mass = min(map(len, groups))
        if mass:
            names.add(name)
            weight += mass
            for side, days in enumerate(groups):
                dates[side].update(days)
                assert F(mass, len(days)) * len(days) == mass
    return len(dates[1]), len(dates[0]), len(names), weight


class Witness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.days, cls.tape, cls.selected = panel()

    def test_calendar_and_all_twenty(self):
        observations, proof = defaultdict(list), defaultdict(list)
        counts = Counter(d for d, _ in self.selected)
        self.assertEqual((len(counts), set(counts.values())), (84, {17}))
        for d in counts:
            self.assertEqual({self.selected[d, i][0] for i in range(17)}, set(range(1, 18)))
        for (d, name), (row, second) in self.selected.items():
            own = self.tape[name]
            h = levels(d, self.days, own, full=True)
            self.assertEqual((h.w, h.m, h.U), (5, 20, 100))
            c = [own[d][i][3] for i in range(1, 7)]
            self.assertEqual([own[d][i][0] for i in (8, 45)], [97, 97])
            s, sides = decide(h, c)
            if row <= 6:
                keys = "AJ A Q AR A2"
                want = ["++...", "..+++", "++...", "+.+++", "+.+++", "+.+++"][row-1]
                self.assertEqual(h.Wr, h.J)
            elif row <= 12:
                keys = "BY B BR B2"
                want = ["++..", "+.++", "++..", "....", "+...", "...."][row-7]
                self.assertEqual((h.W, h.Wr), (104, 104))
                self.assertEqual((h.T, h.Tr), [(99, 99.75), (99.75, 99), (100, 100)][
                    2 if row == 12 else int(row == 8)])
            else:
                keys = "C CR C2"
                want = ["+..", ".++", "+++", ".++", "+++"][row-13]
                if second:
                    prior = d - 14 * DAY
                    self.assertEqual(self.days.index(d) - self.days.index(prior), 10)
                    self.assertEqual(self.selected[prior, name], (row, False))
                    want = ["+..", ".++", "+.+", "..+", "+.+"][row-13]
                    if row == 14:
                        self.assertFalse(decide(h, c[:-1] + [103])[0]["CR"])
                self.assertEqual(h.Mr, max(h.J, 103 if second else 97))
                self.assertEqual((h.M, h.J), MONTH[row-13][:2])
            self.assertEqual("".join("+" if s[k] else "." for k in keys.split()), want, (d, row))
            part = 1 if d.year <= 2018 else 2
            for tag, pair in WITNESS.items():
                span = h.m if tag == "C_R" else h.w if tag in ("A_R", "B_R") else None
                if row in pair:
                    expected = (int(row == pair[0]), 4)
                    self.assertEqual(sides.get(tag), expected, (d, row, tag))
                    proof[part, tag].append((d, name, 4, span, expected[0]))
                if tag in sides:
                    side, index = sides[tag]
                    observations[part, tag].append((d, name, index, span, side))

        self.assertEqual(len(observations), 40)
        # Нет вечерних исполнений. У двух режимов одна и та же дневная сетка.
        total = 0
        for part, years in [(1, range(2015, 2019)), (2, range(2019, 2022))]:
            minima = []
            drops = [(y, None) for y in years] + [(None, i) for i in range(17)]
            for tag in WITNESS:
                rows = observations[part, tag]
                base = support(rows)
                self.assertEqual(base[:2], (12*len(years),)*2, tag)
                for year, name in drops:
                    card = support(rows, year, name)
                    witness = support(proof[part, tag], year, name)
                    bound = (12*(len(years)-1) if year else 8*len(years))
                    self.assertGreaterEqual(min(witness[:2]), bound, tag)
                    self.assertGreaterEqual(witness[2], 9)
                    self.assertTrue(all(x >= y for x, y in zip(card, witness)))
                    self.assertGreaterEqual(min(card[:2]), 20)
                    minima.append(card)
                    total += 1
            print("R%d: 20 labels, %d deletions, minima (left, right, names, mass)" %
                  (part, len(minima)), tuple(map(min, zip(*minima))))
        self.assertEqual(total, 820)

    def test_first_pass_and_boundaries(self):
        h = Levels(100, 99.75, 102, 102, 99, 102, 104, F(299, 3), 104, 5, 20)
        self.assertTrue(decide(h, [101]*6, 100)[0]["Q"])
        self.assertFalse(decide(h, [99]+[101]*5, 101)[0]["Q"])
        self.assertFalse(decide(h, [102]*5+[103])[0]["AJ"])
        for last in [102, 103]:
            s, sides = decide(h, [102]*4 + [103, last])
            self.assertTrue(s["AJ"])
            self.assertEqual(s["A"], last > 102)
            self.assertFalse({"A_N", "A_F"} & sides.keys())
        s, sides = decide(h, [98]+[103]*5)
        self.assertTrue(s["BY"] and not s["B"] and "B_T" not in sides)
        self.assertTrue(decide(h, [99, 99.5, 99, 103, 103, 103])[0]["B"])
        self.assertFalse(decide(h, [99]*3+[103]*3)[0]["B"])
        triples = set()
        for x in product((99, 100, 101, 102, 103), repeat=6):
            s, _ = decide(h, x)
            triples.add((s["Q"], s["A2"], s["C2"]))
            self.assertFalse(s["Q"] and s["A2"] and not s["C2"])
            self.assertFalse(s["CR"] and not s["C2"])
            self.assertFalse(s["B"] and not s["BY"])
            if s["Q"]:
                j = next(i for i, v in enumerate(x) if v > h.U)
                self.assertEqual(s["B"], j >= 2 and x[0] <= h.T < max(x[1:j]))
        examples = {(101, 99, 99, 103, 103, 103): (0, 1, 0), (101, 103, 101, 103, 103, 103): (1, 0, 1),
                    (99, 99, 99, 103, 103, 103): (1, 1, 1), (99, 99, 99, 101, 101, 102): (1, 0, 0),
                    (99, 99, 99, 99, 99, 99): (0, 0, 0)}
        self.assertEqual(triples, set(examples.values()))
        for c, expected in examples.items():
            s, _ = decide(h, c)
            self.assertEqual((s["Q"], s["A2"], s["C2"]), expected)

    def test_extra_pairs(self):
        h = Levels(100, 99, 101, 105, 99, 102, 104, F(299, 3), 100, 5, 1)
        for c, expected in [(WEEK[1][2:], False), ((102, 99, 99, 105, 105, 105), True)]:
            s, _ = decide(h, c)
            self.assertEqual((s["AR"], s["A2"]), (expected, not expected))
        self.assertTrue(decide(h, [101]*6)[0]["CR"])
        self.assertFalse(decide(h, [101]*6)[0]["C2"])
        for row, tr in [(7, F(397, 4)), (8, F(299, 3))]:
            (d, name) = next(k for k, v in self.selected.items() if v == (row, False))
            own = self.tape[name].copy()
            for offset in ([2] if row == 7 else [2, 5]):
                day = d - offset*DAY
                high = own[day][20][1]
                own[day] = {**own[day], 20: (97, high, 94 if row == 7 else 96, 97)}
            updated = levels(d, self.days, own)
            self.assertEqual(updated.Tr, tr)
            s, _ = decide(updated, [98, 99.5, 99.5, 103, 103, 103])
            self.assertEqual((s["BR"], s["B2"]), (row == 7, row == 8))

    def test_calendar_gaps(self):
        d = date(2021, 1, 4)
        own = {x: CORE for x in self.days if x < d}
        mon, fri = date(2020, 12, 28), date(2021, 1, 1)
        # В основном примере декабрь обрезан. Здесь задаём полный переход года.
        for offset in range(5):
            own[mon + offset*DAY] = CORE
        own[mon] = {**CORE, 52: (97, 105, 97, 97)}
        own[fri] = {**CORE, 20: (97, 100, 97, 97)}
        dates = sorted(own)
        ref = levels(d, dates, own)
        self.assertEqual((ref.w, ref.W, ref.Wr, ref.T, ref.Tr), (5, 105, 105, F(299, 3), F(299, 3)))
        partial = {**own, mon: {1: FLAT}}
        self.assertEqual(levels(d, dates, partial).W, 100)
        self.assertIsNone(levels(d, dates, partial, True))
        self.assertIsNone(levels(d, dates, {**own, fri: {1: FLAT}}))
        self.assertIsNone(levels(d, dates, {**own, fri+DAY: {52: FLAT}}))
        self.assertIsNone(levels(d, dates, {**own, mon: {52: FLAT}}))
        reduced = {x: own[x] for x in dates if x != mon}
        self.assertIsNone(levels(d, dates, reduced))
        self.assertEqual(levels(d, sorted(reduced), reduced).w, 4)
        prior = {x: own[x] for x in dates if x < mon}
        self.assertIsNone(levels(d, sorted(prior), prior))
        self.assertEqual(levels(d, dates, {**own, d: {1: FLAT}, d+DAY: CORE}), ref)
        self.assertEqual(levels(d, dates, {**own, mon+DAY: own[mon]}).W, 105)
        for day, raw in [(date(2015, 1, 19), 99.75), (date(2015, 1, 20), 9975.)]:
            divisor = 100 if day >= date(2015, 1, 20) else 1
            prev, exact, after = [F(str(v))/divisor for v in (nextafter(raw, 0), raw, nextafter(raw, 1e5))]
            self.assertTrue(prev < exact == F(399, 4) < after)

    def test_timing_and_costs(self):
        h = Levels(100, 99, 101, 100, 99, 101, 100, 99, 101, 5, 20)
        early = {i: (97, 103, 97, 103) for i in range(1, 7)}

        def attempt(bars, blocked=()):
            signal = all(i in bars for i in early) and decide(
                h, [bars[i][3] for i in early], bars[1][0])[0]["Q"]
            posted = signal and 6 not in blocked
            paid = bars[8][0] if posted and 8 in bars and 8 not in blocked else None
            sold = min((i for i in bars if i >= 45), default=None) if paid else None
            return posted, paid, sold, 47 in bars

        test = {**early, 8: FLAT, 47: FLAT}
        for change in [{}, {0: early[1]}, {7: early[1]}, {8: (97, 120, 97, 120)}]:
            self.assertEqual(attempt({**test, **change}), (True, 97, 47, True))
        self.assertEqual(attempt({**early, 8: FLAT, 48: FLAT}), (True, 97, 48, False))
        self.assertEqual(attempt(early), (True, None, None, False))
        self.assertEqual(attempt({**early, 8: FLAT}), (True, 97, None, False))
        self.assertEqual(attempt(test, [6])[:2], (False, None))
        self.assertEqual(attempt(test, [8])[:2], (True, None))
        self.assertEqual(attempt({**test, 8: (98, 98, 98, 98)})[1], 98)
        self.assertEqual((45-8)*10, 370)
        # Продажа в точке подачи ещё не успела освободить слот.
        for begin, decision, required in [(1, 7, range(1, 7)), (4, 7, range(1, 7)), (45, 48, [47])]:
            window = range(min(begin, min(required)), decision + 1)
            for mask in product((0, 1), repeat=len(window)):
                opened = [i for i, yes in zip(window, mask) if yes]
                sold = next((i for i in opened if i >= begin), None)
                if set(required) <= set(opened):
                    self.assertLess(sold, decision)
        self.assertEqual(180*7*17/F(2000, 2001), F("21430.71"))
        self.assertLess(log(100.09/100), .0009)
        self.assertTrue(100.10 < 100*exp(.001) < 101)
        self.assertEqual([g-10-l for g, l in [(12, 1), (13, 4)]], [1, -1])
        self.assertEqual(max(1, 42/47) - max(1, 5/47), 0)
        outcomes = [None, [], [12, 9], [9, 8]]
        self.assertEqual((len(outcomes), sum(x is not None for x in outcomes),
                          sum(bool(x) for x in outcomes), sum(max(x or [0]) > 10 for x in outcomes)),
                         (4, 3, 2, 1))


if __name__ == "__main__":
    unittest.main()

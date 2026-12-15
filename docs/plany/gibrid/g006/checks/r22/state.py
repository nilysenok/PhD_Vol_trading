"""Synthetic-only causal primitives; this module has no historical input path."""
from datetime import date, timedelta
from fractions import Fraction as F
import math
from exact import rational

EPSILON = F(1, 10 ** 12)


def valid(rv, ticker, day):
    return math.isfinite(float(rv)) and rv >= 0 and not (ticker == 'IRAO' and day == date(2015, 1, 20))


class Prices:
    def __init__(self, ticker):
        self.ticker = ticker
        self.positions = []
        self.s = F(0)
        self.initialized = False

    def receive(self, day, value):
        assert not self.positions or day > self.positions[-1][0]
        ok = valid(value, self.ticker, day)
        q = rational(value) if ok else None
        self.positions.append((day, q))
        if ok:
            if self.initialized:
                self.s = F(21, 23) * self.s + F(2, 23) * q
            else:
                self.s = q
                self.initialized = True

    def issue(self, query):
        assert all(day < query for day, _ in self.positions)
        recent = [q for _, q in self.positions[-22:] if q is not None]
        b = max(EPSILON, sum(recent, F(0)) / len(recent)) if recent else EPSILON
        x = max(EPSILON, self.s)
        return {'B': float(b), 'X': float(x), 'u': len(self.positions),
                'target_idx': len(self.positions) + 23}


def replay(ticker, observations, queries):
    assert observations == sorted(observations, key=lambda x: x[0])
    state, cursor, results = Prices(ticker), 0, []
    for query in sorted(queries):
        while cursor < len(observations) and observations[cursor][0] < query:
            state.receive(*observations[cursor])
            cursor += 1
        results.append((query, state.issue(query)))
    return results


class ErrorArchive:
    def __init__(self):
        self.first = {}
        self.errors = []
        self.revealed = set()

    def issue(self, branch, block, ticker, s, prices, mu_old):
        key = (branch, block, ticker, prices['target_idx'])
        record = dict(key=key, s=s, B=prices['B'], X=prices['X'], mu=mu_old)
        self.first.setdefault(key, record)
        return record

    def reveal(self, record, target_day, y, cut, stop, received):
        first = self.first[record['key']]
        assert first['s'] <= record['s']
        if record is not first or record['key'] in self.revealed:
            return 'duplicate'
        self.revealed.add(record['key'])
        if not (cut <= first['s'] < stop and cut <= target_day < stop):
            return 'outside'
        if not math.isfinite(float(y)) or y < 0:
            return 'invalid'
        assert target_day < received
        a = 1 / rational(first['B']) - 1 / rational(first['X'])
        e = a * (rational(y) - rational(first['B']))
        key = (received, first['key'][3], first['key'][1], first['s'])
        self.errors.append((key, e))
        self.errors.sort()
        return 'ok'

    def recent(self):
        return [e for _, e in self.errors[-22:]]


def g(t):
    return t / (1 + abs(t))


def error_signals(errors):
    assert len(errors) == 22
    mean = sum(errors, F(0)) / 22
    centered = [e - mean for e in errors]
    variance = sum((x * x for x in centered), F(0)) / 22
    pair = sum(((centered[j] + centered[j + 1]) ** 2 for j in range(0, 22, 2)), F(0)) / 22
    u = pair / (2 * variance) if variance else F(10, 21)
    last = g(errors[-1])
    return {'D': (1 + last) / 2, 'U': F(1, 2) + last * (1 - u) / 2,
            'UP': F(1, 2) + last * F(11, 21) / 2,
            'variance': variance, 'pair_u': u}


def market(new, old):
    assert len(new) == len(old) == 22 and min(new + old) > 0
    mean = sum(new, F(0)) / 22
    oldmean = sum(old, F(0)) / 22
    tau = sum((max(x - 1, F(0)) for x in new), F(0)) / 22
    fixed = sum((max(mean * x / oldmean - 1, F(0)) for x in old), F(0)) / 22
    return {'T_S': g(tau - fixed), 'T_M': g(mean), 'T_F': g(fixed),
            'tau': tau, 'fixed': fixed, 'mean': mean}


def measures(rows, days):
    names = sorted({row['ticker'] for row in rows})
    assert len(names) == 17 and days > 0
    nr = {name: sum(r['R'] for r in rows if r['ticker'] == name) for name in names}
    np = {name: sum(r['P'] for r in rows if r['ticker'] == name) for name in names}
    return {'omegaR': [F(r['R'], 17 * days) for r in rows],
            'nuR': None if min(nr.values()) == 0 else [F(r['R'], 17 * nr[r['ticker']]) for r in rows],
            'nuP': None if min(np.values()) == 0 else [F(r['P'], 17 * np[r['ticker']]) for r in rows]}


def donor_market(values, bases, recipient):
    selected = []
    for name in sorted(values):
        value = values[name]
        if name == recipient or not math.isfinite(float(value)) or value <= 0:
            continue
        assert bases[name] > 0
        selected.append(rational(value) / rational(bases[name]))
    return None if len(selected) < 8 else sum(selected, F(0)) / len(selected)

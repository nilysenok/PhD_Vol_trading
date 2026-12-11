"""Pure per-policy/ticker full-closed-date counters; not a money book."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from fractions import Fraction
import math

from c111_values import DataError, day, identifier, timestamp


@dataclass(frozen=True)
class ClosedDay:
    policy: str
    ticker: str
    day: object
    n: object
    e: object
    available_at: datetime


def _number(value):
    if type(value) not in (int, float, Fraction):
        raise DataError("nominal net/exposure must be finite scalar")
    if type(value) is float and not math.isfinite(value):
        raise DataError("nonfinite nominal net/exposure")
    return value


def _closed_day(policy, ticker, financial_day, n, e, available_at):
    policy = identifier(policy, "policy")
    ticker = identifier(ticker, "ticker")
    financial_day = day(financial_day)
    available_at = timestamp(available_at)
    earliest = datetime.combine(financial_day + timedelta(days=1), datetime.min.time())
    if available_at < earliest:
        raise DataError("financial day not fully closed")
    _number(n)
    _number(e)
    if not 0 <= e <= 1:
        raise DataError("unit long-only exposure outside0..1")
    if financial_day.year < 2015 and (n != 0 or e != 0):
        raise DataError("actual pre2015 must be flat")
    return ClosedDay(policy, ticker, financial_day, n, e, available_at)


@dataclass(frozen=True)
class State:
    days: tuple = ()

    def with_day(self, policy, ticker, day, n, e, available_at):
        record = _closed_day(policy, ticker, day, n, e, available_at)
        key = (record.policy, record.ticker, record.day)
        if any((x.policy, x.ticker, x.day) == key for x in self.days):
            raise DataError("duplicate policy/ticker financial date")
        return State(self.days + (record,))

    def counts(self, policy, ticker, signal_time):
        policy = identifier(policy, "policy")
        ticker = identifier(ticker, "ticker")
        signal = timestamp(signal_time)
        w, a = 0, 0
        for record in self.days:
            if (record.policy, record.ticker) != (policy, ticker):
                continue
            if record.day >= signal.date() or record.available_at > signal:
                continue
            active = record.e > 0
            a += int(active)
            w += int(active and record.n > 0)
        return w, a

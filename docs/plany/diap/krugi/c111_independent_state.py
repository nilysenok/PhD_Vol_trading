"""Independent immutable closed-date counters; no paper seed or author state."""
from dataclasses import dataclass
from datetime import datetime, timedelta
import math
from fractions import Fraction
from c111_independent_models import DataError, instant, text


@dataclass(frozen=True)
class Day:
    policy: str
    ticker: str
    day: datetime
    net: object
    exposure: object
    available: datetime


@dataclass(frozen=True)
class State:
    days: tuple = ()

    def add(self, policy, ticker, day, net, exposure, available_at):
        text(policy)
        text(ticker)
        day, available = instant(day), instant(available_at)
        if day.time() != datetime.min.time() or available < day+timedelta(days=1):
            raise DataError('Day must be completely closed before publication')
        if type(net) not in (int, float, Fraction) or type(exposure) not in (int, float, Fraction):
            raise DataError('Nominal net/exposure must be real numbers')
        if ((type(net) is float and not math.isfinite(net))
                or (type(exposure) is float and not math.isfinite(exposure)) or not 0 <= exposure <= 1):
            raise DataError('Invalid full-date net/exposure')
        if day < datetime(2015, 1, 1) and (net != 0 or exposure != 0):
            raise DataError('Real pre2015 state must be flat')
        if any((d.policy, d.ticker, d.day) == (policy, ticker, day) for d in self.days):
            raise DataError('Duplicate closed-date actual record')
        value = Day(policy, ticker, day, net, exposure, available)
        return State(tuple(sorted(self.days+(value,), key=lambda d: (d.day, d.policy, d.ticker))))

    def counts(self, policy, ticker, signal_time):
        text(policy)
        text(ticker)
        signal = instant(signal_time)
        win = active = 0
        for day in self.days:
            if (day.policy != policy or day.ticker != ticker or day.day < datetime(2015, 1, 1)
                    or day.day.date() >= signal.date() or day.available > signal):
                continue
            if day.exposure > 0:
                active += 1
                win += day.net > 0
        return int(win), active

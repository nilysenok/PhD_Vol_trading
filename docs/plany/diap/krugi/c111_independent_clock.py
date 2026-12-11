"""Independent immutable Jan/clean-cold July request cache; errors propagate."""
from dataclasses import dataclass
from datetime import datetime
from c111_independent_models import DataError, fit, instant, integer


@dataclass(frozen=True)
class Request:
    strategy: str
    year: int
    lam: int
    tickers: tuple
    cutoff: datetime
    status: str
    snapshot: object
    error: str = ''


@dataclass(frozen=True)
class Result:
    status: str
    snapshot: object
    cutoff: datetime
    request_ids: tuple
    error: str = ''


class ClockFailure(DataError):
    def __init__(self, clock, result):
        self.clock, self.result = clock, result
        super().__init__(result.error)


@dataclass(frozen=True)
class Clock:
    requests: tuple = ()

    def advance(self, rows, strategy, asof, tickers, lam=100, provider=None):
        return advance(self, rows, strategy, asof, tickers, lam, provider)


def acquire(clock, rows, strategy, year, cutoff, roster, lam, provider):
    key = strategy, year, lam, roster, cutoff
    matches = [r for r in clock.requests if (r.strategy, r.year, r.lam, r.cutoff) ==
               (strategy, year, lam, cutoff)]
    if matches:
        request = matches[0]
        if request.tickers != roster:
            raise DataError('Clock roster identity changed')
        if request.status == 'ERROR':
            result = Result('ERROR', None, cutoff, (key,), request.error)
            raise ClockFailure(clock, result)
        return clock, request
    try:
        model = provider(rows, strategy, cutoff, roster, lam)
    except DataError as error:
        request = Request(*key, 'ERROR', None, str(error))
        updated = Clock(clock.requests+(request,))
        raise ClockFailure(updated, Result('ERROR', None, cutoff, (key,), str(error))) from error
    request = Request(*key, model.status, model)
    return Clock(clock.requests+(request,)), request


def advance(clock, rows, strategy, asof, tickers, lam=100, provider=None):
    asof = instant(asof)
    if asof.year < 2015 or strategy not in ('S5', 'S6') or integer(lam) not in (50, 100, 200):
        raise DataError('Invalid clock strategy/year/lambda')
    roster = tuple(tickers)
    if len(roster) != 17 or len(set(roster)) != 17 or any(type(t) is not str or not t for t in roster):
        raise DataError('Exact17 ticker roster required')
    provider = fit if provider is None else provider
    rows = tuple(rows)
    year, january = asof.year, datetime(asof.year, 1, 1)
    current, first = acquire(clock, rows, strategy, year, january, roster, lam, provider)
    identities = [(strategy, year, lam, roster, january)]
    if first.status == 'VALID' or asof < datetime(year, 7, 1):
        return current, Result(first.status, first.snapshot, january, tuple(identities))
    july = datetime(year, 7, 1)
    current, second = acquire(current, rows, strategy, year, july, roster, lam, provider)
    identities.append((strategy, year, lam, roster, july))
    return current, Result(second.status, second.snapshot, july, tuple(identities))

"""Pure immutable Jan1/single-clean-cold-Jul1 clock, no execution CLI."""

from dataclasses import dataclass
from datetime import datetime

from c111_models import fit_bundle
from c111_values import (DataError, shrink_strength, strategy_name,
                         ticker_names, timestamp)


@dataclass(frozen=True)
class Request:
    strategy: str
    year: int
    lam: int
    tickers: tuple
    cutoff: datetime
    status: str
    snapshot: object
    error: str

    @property
    def request_id(self):
        return f"C111:{self.strategy}:{self.cutoff.isoformat()}:lambda{self.lam}"


@dataclass(frozen=True)
class ClockResult:
    status: str
    effective: object
    cutoff: datetime
    request_ids: tuple
    error: str

    @property
    def snapshot(self):
        return self.effective


class ClockFailure(DataError):
    def __init__(self, clock, result):
        super().__init__(result.error)
        self.clock = clock
        self.result = result


@dataclass(frozen=True)
class Clock:
    requests: tuple = ()

    def advance(self, rows, strategy, asof, tickers, lam=100):
        return advance(self, rows, strategy, asof, tickers, lam)


def _result(clock, request):
    ids = tuple(r.request_id for r in clock.requests
                if (r.strategy, r.year, r.lam) ==
                (request.strategy, request.year, request.lam))
    result = ClockResult(request.status, request.snapshot, request.cutoff,
                         ids, request.error)
    if request.status == "ERROR":
        raise ClockFailure(clock, result)
    return result


def _request(clock, rows, strategy, cutoff, names, lam):
    existing = next((r for r in clock.requests if
                     (r.strategy, r.cutoff, r.lam) == (strategy, cutoff, lam)), None)
    if existing is not None:
        if existing.tickers != names:
            raise DataError("clock ticker identity changed")
        return clock, existing
    try:
        snapshot = fit_bundle(rows, strategy, cutoff, names, lam)
    except DataError as exc:
        record = Request(strategy, cutoff.year, lam, names, cutoff,
                         "ERROR", None, str(exc))
        updated = Clock(clock.requests + (record,))
        _result(updated, record)  # Always raises, carrying durable pure ERROR state.
        raise AssertionError("unreachable ERROR request")
    record = Request(strategy, cutoff.year, lam, names, cutoff,
                     snapshot.status, snapshot, "")
    return Clock(clock.requests + (record,)), record


def advance(clock, rows, strategy, asof, tickers, lam=100):
    if type(clock) is not Clock or type(clock.requests) is not tuple:
        raise DataError("immutable Clock required")
    strategy = strategy_name(strategy)
    asof = timestamp(asof)
    names = ticker_names(tickers)
    lam = shrink_strength(lam)
    if asof.year < 2015:
        raise DataError("actual clock starts2015")
    january = datetime(asof.year, 1, 1)
    july = datetime(asof.year, 7, 1)
    # One generated iterable must remain available for both fixed lazy requests.
    rows = tuple(rows)
    current, first = _request(clock, rows, strategy, january, names, lam)
    result = _result(current, first)
    if first.status == "VALID" or asof < july:
        return current, result
    current, second = _request(current, rows, strategy, july, names, lam)
    return current, _result(current, second)

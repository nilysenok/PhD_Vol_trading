"""Independent scalar C111 reference; generated rows only, no author imports."""
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
import hashlib
import json
import re


class DataError(ValueError):
    pass


def integer(value, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        raise DataError('Strict Python integer required')
    return value


def instant(value):
    if isinstance(value, str):
        pattern = r'\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?)?'
        if re.fullmatch(pattern, value) is None:
            raise DataError('Naive exact ISO datetime required')
        try:
            value = datetime.fromisoformat(value)
        except ValueError as error:
            raise DataError('Invalid datetime') from error
    if not isinstance(value, datetime) or value.tzinfo is not None or getattr(value, 'nanosecond', 0):
        raise DataError('Naive MSK datetime required')
    return datetime(value.year, value.month, value.day, value.hour, value.minute, value.second, value.microsecond)


def text(value):
    if type(value) is not str or not value:
        raise DataError('Nonempty string required')
    return value


def cell(value):
    if not isinstance(value, tuple) or len(value) != 2 or any(type(x) is not int or x not in (0, 1) for x in value):
        raise DataError('Exact two-bit cell required')
    return value


@dataclass(frozen=True)
class Paper:
    ticker: str
    identity: str
    signal: datetime
    end: datetime
    group: tuple
    win: int
    active: int
    target: int


@dataclass(frozen=True)
class Model:
    strategy: str
    cutoff: datetime
    tickers: tuple
    lam: int
    papers: tuple
    excluded: tuple

    @property
    def status(self):
        return 'VALID' if len(self.papers) >= 1000 else 'COLD'

    @property
    def selected_ids(self):
        return tuple(p.identity for p in self.papers)


@dataclass(frozen=True)
class Forecast:
    states: tuple
    excess: Fraction


def eligible(row, strategy, cutoff):
    if type(row) is not dict or row.get('strategy') not in ('S5', 'S6'):
        raise DataError('Typed strategy paper row required')
    if row['strategy'] != strategy:
        return None
    signal = instant(row['signal_time'])
    if signal < datetime(2014, 1, 1) or signal >= cutoff or row.get('label_end') is None:
        return None
    end = instant(row['label_end'])
    if end >= cutoff:
        return None
    if end <= signal:
        raise DataError('Closed endpoint must follow original signal')
    return signal, end


def paper(row, dates, roster):
    identity, ticker = text(row['sample_id']), text(row['ticker'])
    if ticker not in roster:
        raise DataError('Selected ticker outside roster')
    defined = row.get('defined', True)
    if type(defined) is not bool:
        raise DataError('Defined flag must be bool')
    if not defined:
        return None, (identity, ticker, *dates, text(row.get('undefined_reason')))
    if dates[1].time() != datetime.min.time():
        raise DataError('Whole-label availability must be midnight after exit date')
    w, a, y = integer(row['W'], 0), integer(row['A'], 0), integer(row['Yticks'])
    if w > a:
        raise DataError('W exceeds A')
    return Paper(ticker, identity, *dates, cell(row['cell']), w, a, y), None


def fit(rows, strategy, cutoff, tickers, lam=100):
    if strategy not in ('S5', 'S6'):
        raise DataError('Unknown strategy')
    roster = tuple(tickers)
    if len(roster) != 17 or len(set(roster)) != 17 or any(type(t) is not str or not t for t in roster):
        raise DataError('Exactly17 unique ticker strings required')
    if integer(lam) not in (50, 100, 200):
        raise DataError('Unregistered lambda')
    cutoff = instant(cutoff)
    selected, excluded, identities, sources = [], [], set(), set()
    for row in rows:
        dates = eligible(row, strategy, cutoff)
        if dates is None:
            continue
        value, reason = paper(row, dates, roster)
        identity = value.identity if value is not None else reason[0]
        business = (value.ticker, value.signal) if value is not None else (reason[1], reason[2])
        if identity in identities or business in sources:
            raise DataError('Duplicate eligible ID')
        identities.add(identity)
        sources.add(business)
        (selected if value is not None else excluded).append(value if value is not None else reason)
    selected.sort(key=lambda p: (p.signal, p.ticker, p.identity))
    excluded.sort(key=lambda r: (r[2], r[1], r[0]))
    return Model(strategy, cutoff, roster, lam, tuple(selected), tuple(excluded))


def probability(rows, state):
    return sum((p.win, p.active) == state for p in rows)


def predict(model, ticker, group):
    if model.status != 'VALID':
        raise DataError('COLD model cannot predict')
    text(ticker)
    group = cell(group)
    whole = model.papers
    inside = tuple(p for p in whole if p.group == group)
    local = tuple(p for p in inside if p.ticker == ticker)
    states, lam = sorted(set((p.win, p.active) for p in whole)), model.lam
    result = []
    for state in states:
        p0 = Fraction(probability(whole, state), len(whole))
        pc = (probability(inside, state)+lam*p0)/(len(inside)+lam)
        pi = (probability(local, state)+lam*pc)/(len(local)+lam)
        result.append((*state, pi))
    mean = Fraction(sum(p.target for p in whole), len(whole))
    mean = (sum(p.target for p in inside)+lam*mean)/(len(inside)+lam)
    mean = (sum(p.target for p in local)+lam*mean)/(len(local)+lam)
    return Forecast(tuple(result), mean)


def moments(model):
    groups = [(None, None)] + [(None, (a, b)) for a in (0, 1) for b in (0, 1)]
    groups += [(t, (a, b)) for t in model.tickers for a in (0, 1) for b in (0, 1)]
    result = []
    for ticker, group in groups:
        chosen = [p for p in model.papers if (ticker is None or p.ticker == ticker)
                  and (group is None or p.group == group)]
        frequencies = Counter((p.win, p.active) for p in chosen)
        result.append(dict(ticker=ticker, cell=None if group is None else list(group),
            n=str(len(chosen)), sumY=str(sum(p.target for p in chosen)),
            counts=[[str(w), str(a), str(n)] for (w, a), n in sorted(frequencies.items())]))
    return result


def encode(model):
    rows = [dict(ticker=p.ticker, sample_id=p.identity, signal_time=p.signal.isoformat(),
        label_end=p.end.isoformat(), cell=list(p.group), W=str(p.win), A=str(p.active),
        Yticks=str(p.target)) for p in model.papers]
    payload = dict(version='C111-independent-scalar-v1', strategy=model.strategy,
        cutoff=model.cutoff.isoformat(), tickers=list(model.tickers), lam=str(model.lam),
        status=model.status, n=str(len(rows)), selected_ids=list(model.selected_ids), rows=rows,
        excluded=[[r[0], r[1], r[2].isoformat(), r[3].isoformat(), r[4]] for r in model.excluded],
        moments=moments(model))
    payload['model_id'] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return payload


def decimal(value):
    if type(value) is not str or re.fullmatch(r'0|-?[1-9][0-9]*', value) is None:
        raise DataError('Canonical decimal integer string required')
    return int(value)


def decode(payload):
    expected = {'version', 'strategy', 'cutoff', 'tickers', 'lam', 'status', 'n',
                'selected_ids', 'rows', 'excluded', 'moments', 'model_id'}
    if type(payload) is not dict or set(payload) != expected or payload['version'] != 'C111-independent-scalar-v1':
        raise DataError('Unexpected independent model schema')
    rows = []
    for row in payload['rows']:
        if set(row) != {'ticker', 'sample_id', 'signal_time', 'label_end', 'cell', 'W', 'A', 'Yticks'}:
            raise DataError('Unexpected witness schema')
        value = dict(row, strategy=payload['strategy'], cell=tuple(row['cell']), defined=True)
        value.update({key: decimal(row[key]) for key in ('W', 'A', 'Yticks')})
        rows.append(value)
    for r in payload['excluded']:
        if type(r) is not list or len(r) != 5:
            raise DataError('Unexpected exclusion schema')
        rows.append(dict(strategy=payload['strategy'], sample_id=r[0], ticker=r[1],
            signal_time=r[2], label_end=r[3], defined=False, undefined_reason=r[4]))
    model = fit(rows, payload['strategy'], payload['cutoff'], payload['tickers'], decimal(payload['lam']))
    if encode(model) != payload:
        raise DataError('Model witness/moments/ID crossbinding mismatch')
    return model

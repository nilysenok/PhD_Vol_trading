"""C113 background support only. No loader, financial outcomes, fitting or trading."""
from collections import Counter

import numpy as np
import pandas as pd

from c109_spec import GROUPS
from c110_source import prepare, admission, event_features
from c110_spec import SOURCE_FIELDS, deadline
from c111_values import strategy_name, ticker_names

START = pd.Timestamp('2014-01-01')
SLOTS = {'S5': 41, 'S6': 36}


def midnight(day):
    if (not isinstance(day, pd.Timestamp) or day.tz is not None
            or pd.isna(day) or day != day.normalize()):
        raise ValueError('Naive MSK midnight required')


def slot(strategy, index, day):
    midnight(day)
    strategy_name(strategy)
    if not isinstance(index, (int, np.integer)) or isinstance(index, bool) or not 0 <= index < 17 or day.weekday() >= 5:
        raise ValueError('Expected fixed weekday and index 0..16')
    k = (day.toordinal()+int(index)) % SLOTS[strategy]
    return day + pd.Timedelta(minutes=660+10*k)


def prefix(raw, cutoff):
    if not set(SOURCE_FIELDS).issubset(raw):
        raise ValueError('Missing raw field')
    times = pd.to_datetime(raw.vremya)
    if times.dt.tz is not None or times.isna().any():
        raise ValueError('Bad MSK time')
    rows = raw.loc[(times >= START)&(times < cutoff), list(SOURCE_FIELDS)].copy()
    rows['vremya'] = times.loc[(times >= START)&(times < cutoff)]
    if not rows.vremya.is_monotonic_increasing or rows.vremya.duplicated().any():
        raise ValueError('Duplicate or unordered raw bars')
    if (rows.vremya.diff() < pd.Timedelta(minutes=10)).any():
        raise ValueError('Overlapping raw bars')
    if rows.empty:
        return rows
    if not all(isinstance(v, (bool, np.bool_)) for v in rows.zapret_div):
        raise ValueError('Invalid dividend ban')
    for key in ('open', 'high', 'low', 'close', 'volume', 'div'):
        rows[key] = pd.to_numeric(rows[key], errors='raise').astype(float)
        if not np.isfinite(rows[key]).all():
            raise ValueError('Nonfinite '+key)
        if key == 'volume' and (rows[key] < 0).any():
            raise ValueError('Negative volume')
        if key not in ('volume', 'div') and (rows[key] <= 0).any():
            raise ValueError('Nonpositive price')
    return rows


def observed(context, row, strategy, cutoff, times, selected):
    if row.volume == 0:
        return 'ZERO'
    if not row.source_ready:
        return 'WARMUP'
    event_features(row, strategy)
    if not admission(context, row, strategy)[1]:
        return 'WARMUP'
    first = times.searchsorted(row.decision_time)
    if first == len(times) or times[first] >= row.den + pd.Timedelta(hours=18):
        return 'UNFILLED'
    if context['bars'].zapret_div.iat[first]:
        return 'DIV'
    end = times.searchsorted(deadline(times[first], strategy))
    if end == len(times):
        return 'OPEN'
    available = times[end].normalize() + pd.Timedelta(days=1)
    if available >= cutoff:
        return 'PURGED'
    selected.append([context['ticker'], row.vremya.isoformat(), times[first].isoformat(),
                     times[end].isoformat(), available.isoformat()])
    return 'SELECTED'


def support(basket, strategy, cutoff):
    midnight(cutoff)
    if cutoff.year < 2015 or cutoff.day != 1 or cutoff.month not in (1, 7):
        raise ValueError('Cutoff must be January or July 1 from 2015')
    strategy_name(strategy)
    if not isinstance(basket, dict) or set(basket) != {t for group in GROUPS for t in group}:
        raise ValueError('C113 requires the reference 17 tickers')
    names = sorted(ticker_names(list(basket)))
    days = pd.bdate_range(START, cutoff-pd.Timedelta(days=1))
    counts, selected = Counter(), []
    for i, ticker in enumerate(names):
        rows = prefix(basket[ticker], cutoff)
        if rows.empty:
            counts['MISSING'] += len(days)
            continue
        context = prepare(rows, ticker)
        times = pd.DatetimeIndex(context['bars'].vremya)
        schedule = {slot(strategy, i, day) for day in days}
        for row in context['standard'].itertuples():
            if row.vremya in schedule:
                schedule.remove(row.vremya)
                counts[observed(context, row, strategy, cutoff, times, selected)] += 1
        if schedule:
            counts['MISSING'] += len(schedule)
    selected.sort(key=lambda x: (x[1], x[0]))
    n = len(selected)
    if (sum(counts.values()) != 17*len(days) or counts['SELECTED'] != n
            or len({(r[0], r[1][:10]) for r in selected}) != n):
        raise ValueError('Background stock-day inventory mismatch')
    return dict(strategy=strategy, cutoff=cutoff.isoformat(), tickers=names, selected=selected,
                counts=dict(counts), N=n, status='VALID' if n >= 1000 else 'COLD')

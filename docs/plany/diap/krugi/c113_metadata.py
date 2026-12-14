"""Structural upper bound from verified C112 readiness projections only."""
from collections import Counter

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype

from c109_spec import GROUPS
from c110_spec import deadline
from c113_support import START, midnight, slot

NAMES = sorted(t for group in GROUPS for t in group)
COLUMNS = dict(positions=['ticker', 'vremya', 'zapret_div'],
               source_native=['ticker', 'vremya', 'volume', 'source_ready'],
               source_common=['ticker', 'den', 'A20', 'Q0', 'A20_defined', 'Q0_defined'])


def partition(table, keys, cutoff):
    optional = keys == COLUMNS['source_native']
    if (sorted(table.columns) != sorted(keys) or not set(table.ticker).issubset(NAMES)
            or (not optional and set(table.ticker) != set(NAMES))):
        raise ValueError('Unexpected projection or universe')
    for key in keys[2:]:
        series = table[key]
        if key in ('A20', 'Q0', 'volume'):
            if not is_numeric_dtype(series) or is_bool_dtype(series):
                raise ValueError('Invalid projected number')
            values = series.to_numpy(float, na_value=np.nan)
            if np.isinf(values).any() or (values < 0).any() or (key == 'volume' and np.isnan(values).any()):
                raise ValueError('Invalid projected data')
        elif not all(isinstance(v, (bool, np.bool_)) for v in series):
            raise ValueError('Invalid projected flag')
    groups = {}
    for ticker, part in table.groupby('ticker', sort=False):
        result = part.set_index(keys[1])
        idx = result.index
        if (not isinstance(idx, pd.DatetimeIndex) or idx.tz is not None or idx.hasnans
                or not idx.is_unique or not idx.is_monotonic_increasing
                or idx[0] < START or idx[-1] >= cutoff):
            raise ValueError('Invalid prefix index')
        groups[ticker] = result
    if optional:
        for ticker in set(NAMES)-set(groups):
            groups[ticker] = table.iloc[:0].set_index(keys[1])
    return groups


def validate_calendar(times, native, common):
    if (times[1:]-times[:-1] < pd.Timedelta(minutes=10)).any():
        raise ValueError('Overlapping raw bars')
    standard = times[(times.dayofweek < 5)&(times.hour >= 10)&(times.hour < 19)]
    if not standard.equals(native.index) or not times.normalize().unique().equals(common.index):
        raise ValueError('Incomplete calendars')
    history = standard.normalize().unique().searchsorted(common.index)
    for field, required in [('A20', 21), ('Q0', 20)]:
        expected = history >= required
        if not np.array_equal(expected, common[field+'_defined']):
            raise ValueError('Invalid readiness history')
        if common.loc[expected, field].isna().any():
            raise ValueError('Missing defined context')


def classify(ticker, signal, raw, native, common, strategy, cutoff, selected):
    if signal not in native.index:
        return 'MISSING'
    if native.at[signal, 'volume'] == 0:
        return 'ZERO'
    day = signal.normalize()
    if not native.at[signal, 'source_ready'] or not common.at[day, 'ready']:
        return 'WARMUP'
    times = raw.index
    i = times.searchsorted(signal+pd.Timedelta(minutes=10))
    if i == len(times) or times[i] >= day+pd.Timedelta(hours=18):
        return 'UNFILLED'
    if raw.zapret_div.iat[i]:
        return 'DIV'
    j = times.searchsorted(deadline(times[i], strategy))
    if j == len(times):
        return 'OPEN'
    end = times[j].normalize()+pd.Timedelta(days=1)
    if end >= cutoff:
        return 'PURGED'
    selected.append([ticker, signal.isoformat(), times[i].isoformat(), times[j].isoformat(), end.isoformat()])
    return 'SELECTED'


def metadata(raw, native, common, strategy, cutoff):
    midnight(cutoff)
    if cutoff.year < 2015 or cutoff.day != 1 or cutoff.month not in (1, 7):
        raise ValueError('Invalid cutoff')
    groups = [partition(table, keys, cutoff) for table, keys in zip((raw, native, common), COLUMNS.values())]
    days = pd.bdate_range(START, cutoff-pd.Timedelta(days=1))
    selected, counts = [], Counter()
    for i, ticker in enumerate(NAMES):
        bars, std, context = (g[ticker] for g in groups)
        validate_calendar(bars.index, std, context)
        context['ready'] = (context.A20_defined & context.Q0_defined & (context.A20 > 0) & (context.Q0 > 0))
        for day in days:
            signal = slot(strategy, i, day)
            counts[classify(ticker, signal, bars, std, context, strategy, cutoff, selected)] += 1
    selected.sort(key=lambda r: (r[1], r[0]))
    n = len(selected)
    if sum(counts.values()) != 17*len(days) or n != len({(r[0],r[1][:10]) for r in selected}):
        raise ValueError('Physical support inconsistent')
    return dict(strategy=strategy, cutoff=cutoff.isoformat(), tickers=NAMES.copy(), counts=dict(counts),
                selected=selected, N=n, status='VALID' if n >= 1000 else 'COLD')

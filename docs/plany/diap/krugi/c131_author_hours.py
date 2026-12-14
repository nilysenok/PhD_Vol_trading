"""C131 author. First eligible discount with eight completed prior hours."""
import numpy as np
import pandas as pd

from c114_votes import EVENTS, STEP
from c118_sides import CROSSES, EVENING, evaluate

HOURS = 'ticker at bar d1 d2 d3 d4 m_mask b_mask ready discount anchor reason'.split()
BITS = ((1,-1), (1,0), (1,1), (2,-1), (2,0), (2,1), (3,0), (4,0))
_FILTER = {'T': 18, 'DAY': 18, 'LEFT': 9, 'RIGHT': 36, 'OLD': 192, 'BASE': 0}
_INT = {'bar', 'end_bar', 'direction', 'open_bar', 'm_mask', 'b_mask'}
_DATETIME = {'day', 'at', 'd1', 'd2', 'd3', 'd4', 'signal_start', 'signal_time',
             'signal_date', 'decision_time', 'timestamp', 'cap'}
_FLOAT = {'level', 'typical', 'weight', 'Q0', 'L_star', 'old_x', 'x', 'delta_x', 'fee', 'price'}
_BOOL = {'ready', 'volume_ok', 'qualified', 'admitted', 'admission_ready', 'discount',
         'anchor', 'selected', 'g', 'free', 'occupied', 'sold', 'spent', 'active'}


def typed(frame):
    types = {c: ('int64' if c in _INT else 'datetime64[ns]' if c in _DATETIME
                 else 'float64' if c in _FLOAT else 'bool' if c in _BOOL else 'object')
             for c in frame}
    return frame.astype(types).reset_index(drop=True)


def passes(policy, mask):
    required = _FILTER[policy]
    return (mask & required) == required


def clock(start, horizon):
    days = pd.bdate_range(start.normalize(), horizon.normalize())
    times = days.repeat(6) + pd.to_timedelta(np.tile(np.arange(11, 17), len(days)), unit='h')
    return times[(times >= start) & (times <= horizon)]


def _past(std, dates, times):
    """Last four *own* STANDARD dates, no skipping a date because of gaps."""
    previous = dates.searchsorted(times.normalize(), side='left')
    dated = [dates.insert(len(dates), pd.NaT).take(np.where(previous >= j, previous-j, -1))
             for j in range(1, 5)]
    # Column h-10 is a signed bit for [h,h+1), or -1 if an exact slot is missing.
    matrix = np.full((len(dates)+1, 8), -1, dtype=np.int8)
    if len(std):
        starts = dates.repeat(8) + pd.to_timedelta(np.tile(np.arange(10,18), len(dates)), unit='h')
        slots = starts.repeat(6) + pd.to_timedelta(np.tile(np.arange(6)*10, len(starts)), unit='min')
        indices = pd.DatetimeIndex(std.vremya).get_indexer(slots).reshape(-1, 6)
        # A missing slot is never an iloc[-1] lookup into the end of the series.
        full = np.flatnonzero((indices >= 0).all(axis=1))
        full = full[(std.volume.to_numpy()[indices[full]] > 0).all(axis=1)]
        matrix.reshape(-1)[full] = (std.close.to_numpy()[indices[full, -1]]
                                   > std.open.to_numpy()[indices[full, 0]])
    m = np.zeros(len(times), dtype=np.int64)
    b = np.zeros_like(m)
    for k, (j, shift) in enumerate(BITS):
        state = matrix[np.where(previous >= j, previous-j, -1), times.hour.to_numpy()+shift-10]
        m |= (state >= 0).astype(np.int64) << k
        b |= (state == 1).astype(np.int64) << k
    return dated, m, b


def _hours(ctx, times):
    ticker, std = ctx['ticker'], ctx['standard']
    dated, mask, positive = _past(std, ctx['source_days'].index, times)
    source = std.set_index('decision_time').reindex(times)
    daily = ctx['days'].reindex(times.normalize())
    missing = source.bar.isna().to_numpy()
    zero = source.volume.eq(0).to_numpy()
    cold = source[['R3', 'Wstd', 'A14', 'Vbar20']].isna().any(axis=1).to_numpy()
    cold |= daily[['A20', 'Q0']].isna().any(axis=1).to_numpy()
    bad = source[['A14', 'Vbar20']].le(0).any(axis=1).to_numpy()
    bad |= daily[['A20', 'Q0']].le(0).any(axis=1).to_numpy()
    reasons = np.select([missing, zero, cold, bad],
                        ['missing', 'zero', 'cold', 'nonpositive'], default='ready')
    ready = reasons == 'ready'
    level = (source.Wstd - .6*source.A14).to_numpy()
    discount = ready & (source.close.to_numpy() <= level)
    anchor = discount & (mask == 255)
    first = pd.Series(times[anchor], index=times[anchor].normalize()).groupby(level=0).min()
    cutoff = first.reindex(times.normalize())
    keep = cutoff.isna().to_numpy() | (times <= cutoff.to_numpy())
    rows = pd.DataFrame(dict(ticker=ticker, at=times, bar=source.bar.fillna(-1).to_numpy(),
        d1=dated[0], d2=dated[1], d3=dated[2], d4=dated[3], m_mask=mask, b_mask=positive,
        ready=ready, discount=discount, anchor=anchor, reason=reasons))
    events = []
    for i in np.flatnonzero(anchor & keep):
        at = times[i]
        sid = f'C131|S6|{ticker}|{at.isoformat()}|DAY'
        events.append((ticker, sid, 'S6', int(source.bar.iat[i]), at-STEP, at, at.normalize(),
                       True, daily.Q0.iat[i], level[i], 'day'))
    return rows.loc[keep], events


def hours(contexts, start, horizon):
    times = clock(start, horizon)
    rows, day = [], []
    for ticker in sorted(contexts):
        frame, events = _hours(contexts[ticker], times)
        rows.append(frame)
        day.extend(events)
    return typed(pd.concat(rows, ignore_index=True)), typed(pd.DataFrame(day, columns=EVENTS))


def night(contexts, damage):
    old = evaluate(contexts, 'C118:S6-1', 0, damage)
    return {k: typed(v.sort_values(['ticker', 'bar', 'direction'] if k == 'crossings'
                                    else ['ticker', 'day' if k == 'evening' else 'bar']))
            for k, v in old.items()}


def source(cache, policy, start, horizon, damage):
    if policy == 'DAY':
        out = {k: typed(pd.DataFrame(columns=cols)) for k, cols in
               [('crossings', CROSSES), ('evening', EVENING), ('events', EVENTS)]}
    else:
        if cache.night is None:
            cache.night = night(cache.contexts, damage)
        out = {k: v.copy() for k, v in cache.night.items()}
    if policy == 'REF118':
        out['day_hours'] = typed(pd.DataFrame(columns=HOURS))
    else:
        if cache.hours is None:
            cache.hours = hours(cache.contexts, start, horizon)
        frame, events = cache.hours
        out['day_hours'] = frame.copy()
        both = pd.concat([events, out['events']], ignore_index=True)
        out['events'] = typed(both.sort_values(['ticker', 'bar'], kind='stable'))
    return out

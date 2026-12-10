"""Own C105 prior-day context and closed-prefix lookup; no author signals."""
import numpy as np
import pandas as pd
from c104_independent_patterns import prepare as prior_context


def prepare(raw):
    out = prior_context(raw)
    b, daily, days = out['bars'], out['standard'], out['days']
    daily['S2'] = daily.P-daily.high+daily.low
    days['S2'] = [daily.S2.iloc[j] if j >= 0 else np.nan
                  for j in daily.index.searchsorted(days.index, side='left')-1]
    days = days.rename(columns={'atr20': 'A', 'vol20': 'Q0', 'close': 'Cprev'})
    days['ready'] = np.isfinite(days).all(axis=1)&(days.A > 0)&(days.Q0 > 0)
    levels = days.reindex(b.den).reset_index(drop=True)
    prefix = pd.DataFrame({'W': out['vwap']})
    prefix['T'] = b.typical.groupby(b.den).cumsum()/b.groupby('den').cumcount().add(1)
    prefix['npos'] = b.vplus.gt(0).groupby(b.den).cumsum()
    previous = np.full(len(b), -1, dtype=int)
    for _, indices in b[out['standard_mask']].groupby('den').groups.items():
        indices = list(indices)
        previous[indices[1:]] = indices[:-1]
    indices = np.flatnonzero(b.vplus.gt(0).to_numpy())
    return dict(bars=b, standard=daily, days=days, levels=levels,
                prefix=prefix, previous_standard=previous, own_ends=b.decision_time.to_numpy(),
                own_positive=indices, own_positive_ends=b.decision_time.iloc[indices].to_numpy())


def quote(context, instant, positive=False):
    b = context['bars']
    ends = context.get('own_ends')
    if ends is None:
        eligible = b.decision_time.le(pd.Timestamp(instant))
        if positive:eligible &= b.vplus.gt(0)
        indices = np.flatnonzero(eligible.to_numpy())
        return int(indices[-1]) if len(indices) else None
    if positive:
        j = np.searchsorted(context['own_positive_ends'],pd.Timestamp(instant).to_datetime64(),side='right')-1
        return int(context['own_positive'][j]) if j >= 0 else None
    j = np.searchsorted(ends,pd.Timestamp(instant).to_datetime64(),side='right')-1
    return int(j) if j >= 0 else None


def fresh(context, instant):
    i = quote(context, instant, True)
    if i is None:
        return None
    row, instant = context['bars'].iloc[i], pd.Timestamp(instant)
    return i if row.den == instant.normalize() and instant-row.decision_time <= pd.Timedelta(minutes=20) else None


def baseline(context, day):
    day = pd.Timestamp(day).normalize()
    i = quote(context, day+pd.Timedelta(hours=11))
    if i is None or context['bars'].den.iloc[i] != day:
        return None
    level, prefix = context['levels'].iloc[i], context['prefix'].iloc[i]
    if not level.ready or prefix.npos < 6 or not np.isfinite(prefix.W):
        return None
    return dict(W0=float(prefix.W), A=float(level.A), Q0=float(level.Q0))

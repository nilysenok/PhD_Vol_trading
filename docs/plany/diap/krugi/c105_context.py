"""Pure C105 causal feature arrays. No market loaders or counterfactual PnL."""
import numpy as np
import pandas as pd
from c103_inputs import normalize, standard_days, complete_blocks


def prepare(raw):
    b = normalize(raw)
    if len(b) > 1 and (b.vremya.iloc[1:].to_numpy() < b.decision_time.iloc[:-1].to_numpy()).any():
        raise ValueError('Overlapping raw M10 bars')
    d = standard_days(b)
    d['R1'], d['R2'] = 2*d.P-d.low, d.P+d.high-d.low
    dates = pd.DatetimeIndex(b.den.unique())
    previous = d.index.searchsorted(dates, side='left')-1
    days = pd.DataFrame(index=dates)
    for dest, source in dict(P='P', S1='S1', S2='S2', R1='R1', R2='R2',
                              A='atr20', Q0='vol20', Cprev='close').items():
        days[dest] = [d[source].iloc[j] if j >= 0 else np.nan for j in previous]
    days['ready'] = np.isfinite(days).all(axis=1)&(days.A > 0)&(days.Q0 > 0)
    levels = days.reindex(b.den).reset_index(drop=True)
    q = b.vplus.groupby(b.den).cumsum()
    prefix = pd.DataFrame(dict(W=(b.typical*b.vplus).groupby(b.den).cumsum()/q.where(q > 0),
        T=b.typical.groupby(b.den).expanding().mean().reset_index(level=0, drop=True).sort_index(),
        npos=(b.vplus > 0).groupby(b.den).cumsum()))
    standard = (b.minute >= 600)&(b.minute < 1140)&(b.vremya.dt.weekday < 5)
    previous_standard = np.full(len(b), -1, dtype=int)
    last = {}
    for i in np.flatnonzero(standard.to_numpy()):
        previous_standard[i] = last.get(b.den.iloc[i], -1)
        last[b.den.iloc[i]] = int(i)
    positive = np.flatnonzero(b.vplus.to_numpy() > 0)
    return dict(bars=b, standard=d, days=days, levels=levels,
        prefix=prefix, hours=complete_blocks(b, 60), previous_standard=previous_standard,
        decision_times=pd.DatetimeIndex(b.decision_time), positive_indices=positive,
        positive_times=pd.DatetimeIndex(b.decision_time.iloc[positive]))


def prepare_basket(raws):
    return {ticker: prepare(raw) for ticker, raw in sorted(raws.items())}


def at(context, time, positive=False):
    """Last observed closed bar, never forward-filled from future timestamps."""
    b = context['bars']
    if positive:
        indices = context['positive_indices']
        j = context['positive_times'].searchsorted(time, side='right')-1
        return int(indices[j]) if j >= 0 else None
    j = context['decision_times'].searchsorted(time, side='right')-1
    return int(j) if j >= 0 else None


def fresh(context, time):
    j = at(context, time, positive=True)
    if j is None:
        return None
    row = context['bars'].iloc[j]
    time = pd.Timestamp(time)
    if row.den != time.normalize() or time-row.decision_time > pd.Timedelta(minutes=20):
        return None
    return j


def baseline(context, day):
    cutoff = pd.Timestamp(day)+pd.Timedelta(hours=11)
    j = at(context, cutoff)
    if j is None or context['bars'].den.iloc[j] != pd.Timestamp(day):
        return None
    level, prefix = context['levels'].iloc[j], context['prefix'].iloc[j]
    if not level.ready or prefix.npos < 6 or not np.isfinite(prefix.W):
        return None
    return dict(W0=float(prefix.W), A=float(level.A), Q0=float(level.Q0))

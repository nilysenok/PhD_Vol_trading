"""Sparse atomic-noon features from cached causal prefix arrays, no loaders."""
import numpy as np
import pandas as pd
from c108_models import bin_features


def prepare(frames):
    result = {}
    for ticker, raw in sorted(frames.items()):
        time = raw.vremya.to_numpy(dtype='datetime64[ns]')
        if len(time) > 1 and (np.diff(time) < np.timedelta64(10, 'm')).any():
            raise ValueError('Raw M10 timestamps overlap or are unsorted')
        dates = time.astype('datetime64[D]')
        volume = np.maximum(raw.volume.to_numpy(dtype=float), 0.)
        typical = ((raw.high.to_numpy(float)+raw.low.to_numpy(float))+raw.close.to_numpy(float))/3.
        weighted, total = np.zeros(len(time)), np.zeros(len(time))
        counts = np.zeros(len(time), dtype=np.int64)
        first = np.flatnonzero(np.r_[True, dates[1:] != dates[:-1]]) if len(time) else []
        for start, end in zip(first, list(first[1:])+[len(time)]):
            weighted[start:end] = np.cumsum(typical[start:end]*volume[start:end], dtype=np.float64)
            total[start:end] = np.cumsum(volume[start:end], dtype=np.float64)
            counts[start:end] = np.cumsum(volume[start:end] > 0)
        positive = np.flatnonzero(volume > 0)
        result[ticker] = dict(time=time, dates=dates, end=time+np.timedelta64(10, 'm'),
            close=raw.close.to_numpy(dtype=float), volume=volume, weighted=weighted,
            total=total, counts=counts, positive=positive,
            positive_end=time[positive]+np.timedelta64(10, 'm'))
    return result


def positive_asof(context, time):
    j = context['positive_end'].searchsorted(time, side='right')-1
    return None if j < 0 else int(context['positive'][j])


def primitive(context, levels, clock):
    fields = [levels.get(key, np.nan) for key in ('P', 'A', 'Q0')]
    if not np.isfinite(fields).all() or min(fields) <= 0:
        return dict(ready=False, reason='past_levels')
    date, lag_clock = clock.astype('datetime64[D]'), clock-np.timedelta64(60, 'm')
    quote, lag = positive_asof(context, clock), positive_asof(context, lag_clock)
    prefix = int(context['end'].searchsorted(clock, side='right')-1)
    if prefix < 0 or context['dates'][prefix] != date or context['counts'][prefix] < 6:
        return dict(ready=False, reason='prefix_support')
    for index, target in ((quote, clock), (lag, lag_clock)):
        if (index is None or context['dates'][index] != date
                or target-context['end'][index] > np.timedelta64(20, 'm')):
            return dict(ready=False, reason='quote_or_lag')
    c, old = context['close'][quote], context['close'][lag]
    pv, v = context['weighted'][prefix], context['total'][prefix]
    if not np.isfinite([c, old, pv, v]).all() or min(c, old, v) <= 0:
        raise ValueError('Nonfinite/invalid defined current quote or prefix')
    p, a, q0 = fields
    w, q, r = pv/v, v/q0, (c-old)/a
    return dict(ready=True, reason='ready', C=float(c), W=float(w), q=float(q), r=float(r),
        zP=float((c-p)/a), zW=float((c-w)/a), basis=float((p-w)/a),
        P=float(p), A=float(a), Q0=float(q0), quote_bar=quote, lag_bar=lag,
        prefix_bar=prefix, quote_time=pd.Timestamp(context['end'][quote]),
        lag_time=pd.Timestamp(context['end'][lag]), prefix_time=pd.Timestamp(context['end'][prefix]))


def median(values):
    values = sorted(float(x) for x in values)
    middle = len(values)//2
    return values[middle] if len(values) % 2 else (values[middle-1]+values[middle])/2.


def own_clock(context, time):
    start = time-np.timedelta64(10, 'm')
    index = int(context['time'].searchsorted(start))
    return index if index < len(context['time']) and context['time'][index] == start and context['volume'][index] > 0 else None


def feature_row(ticker, context, primitives, clock, relative=False):
    signal = own_clock(context, clock)
    own = primitives[ticker]
    base = dict(features=None, bins=None, ready=False, reason=own['reason'],
        primitive_ready=bool(own['ready']), signal_bar=signal, signal_time=pd.Timestamp(clock),
        peer_ids=[], joint_ready=False)
    if signal is None:
        base['reason'] = 'no_own_positive_noon'
        return base
    if not own['ready']:
        return base
    peers = [name for name, value in primitives.items() if name != ticker and value['ready']]
    base['peer_ids'] = peers
    if len(peers) < 8:
        base['reason'] = 'peer_support'
        return base
    values = [primitives[name] for name in peers]
    z0 = own['zP']-(median(x['zP'] for x in values) if relative else 0.)
    z1 = own['zW']-(median(x['zW'] for x in values) if relative else 0.)
    breadth = sum(1 if x['C'] > x['P'] else -1 if x['C'] < x['P'] else 0 for x in values)/len(values)
    features = [z0, z1, own['r'], own['q'], breadth,
                own['q']-median(x['q'] for x in values), own['r']-median(x['r'] for x in values), own['basis']]
    bins = bin_features([features])[0].tolist()
    base.update(own, features=features, bins=bins, ready=True, reason='ready', signal_bar=signal)
    base['peer_details'] = [dict(ticker=name, **primitives[name]) for name in peers]
    return base


def snapshot(frames, levels, clock, *, context=None):
    context = prepare(frames) if context is None else context
    if set(context) != set(frames):
        raise ValueError('Clock context/ticker inventory mismatch')
    clock = pd.Timestamp(clock).to_datetime64()
    primitives = {ticker: primitive(context[ticker], levels.get(ticker, {}), clock)
                  for ticker in sorted(frames)}
    result = {ticker: feature_row(ticker, context[ticker], primitives, clock, False)
              for ticker in sorted(frames)}
    joint = len(frames) == 17 and all(row['ready'] for row in result.values())
    for row in result.values():
        row['joint_ready'] = joint
    return result


def noon_features(frames, levels, day, relative=False, *, context=None):
    if relative:
        raise ValueError('C108 uses pointwise features for every centre')
    return snapshot(frames, levels, pd.Timestamp(day).normalize()+pd.Timedelta(hours=12),
                    context=context)


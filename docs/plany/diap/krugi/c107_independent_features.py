"""Independent fixed-noon primitive/peer feature oracle from raw fixtures."""
import math
import pandas as pd
from c107_independent_fit import bin_features


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    return ordered[n//2] if n % 2 else (ordered[n//2-1] + ordered[n//2]) / 2


def prepare_context(frames):
    result = {}
    for ticker, raw in frames.items():
        times = pd.DatetimeIndex(raw['vremya'])
        groups = {}
        for i, day in enumerate(times.normalize()):
            groups.setdefault(day, []).append(i)
        result[ticker] = (times, times+pd.Timedelta(minutes=10), groups)
    return result


def _primitive(raw, levels, day, context):
    times, end, groups = context
    noon = day + pd.Timedelta(hours=12)
    indices = [i for i in groups.get(day, []) if end[i] <= noon]
    positive = [i for i in indices if float(raw.iloc[i]['volume']) > 0]
    signal = next((i for i in indices if times[i] == day + pd.Timedelta(hours=11, minutes=50)), None)
    own = signal is not None and signal in positive
    if len(positive) < 6 or not levels:
        return None, signal, own
    p, a, q0 = [float(levels.get(k, math.nan)) for k in ('P', 'A', 'Q0')]
    if not all(math.isfinite(v) and v > 0 for v in (p, a, q0)):
        return None, signal, own
    quote = positive[-1]
    hour = day + pd.Timedelta(hours=11)
    lag = [i for i in positive if end[i] <= hour]
    if noon - end[quote] > pd.Timedelta(minutes=20) or not lag:
        return None, signal, own
    if hour - end[lag[-1]] > pd.Timedelta(minutes=20):
        return None, signal, own
    volume = turnover = 0.
    for i in indices:
        row = raw.iloc[i]
        v = max(float(row['volume']), 0.)
        typical = ((float(row['high']) + float(row['low'])) + float(row['close'])) / 3
        volume += v
        turnover += typical * v
    c = float(raw.iloc[quote]['close'])
    c60 = float(raw.iloc[lag[-1]]['close'])
    w = turnover / volume
    q = volume / q0
    r = (c - c60) / a
    values = (c, c60, w, q, r, p, a)
    if not all(math.isfinite(v) for v in values):
        raise ValueError('nonfinite defined primitive')
    return dict(c=c, w=w, q=q, r=r, p=p, a=a), signal, own


def noon_features(frames, levels, day, relative=False, *, context=None):
    day = pd.Timestamp(day).normalize()
    context = prepare_context(frames) if context is None else context
    primitives = {ticker: _primitive(raw, levels.get(ticker), day, context[ticker])
                  for ticker, raw in sorted(frames.items())}
    joint = len(primitives) == 17 and all(p is not None and own
                                        for p, _, own in primitives.values())
    result = {}
    for ticker, (p, signal, own) in primitives.items():
        peers = [t for t, (v, _, _) in primitives.items() if t != ticker and v is not None]
        ready = p is not None and own and len(peers) >= 8 and day.weekday() < 5
        feature = None
        if ready:
            neighbours = [primitives[t][0] for t in peers]
            b = sum((v['c'] > v['p']) - (v['c'] < v['p']) for v in neighbours) / len(peers)
            z_p, z_w = (p['c']-p['p'])/p['a'], (p['c']-p['w'])/p['a']
            if relative:
                z_p -= _median([(v['c']-v['p'])/v['a'] for v in neighbours])
                z_w -= _median([(v['c']-v['w'])/v['a'] for v in neighbours])
            feature = [z_p, z_w, p['r'], p['q'], b,
                       p['q']-_median([v['q'] for v in neighbours]),
                       p['r']-_median([v['r'] for v in neighbours]),
                       (p['p']-p['w'])/p['a']]
        result[ticker] = dict(features=feature, bins=bin_features([feature])[0] if ready else None,
                              ready=ready, reason='ready' if ready else 'undefined',
                              primitive_ready=p is not None, signal_bar=signal,
                              signal_time=day+pd.Timedelta(hours=12),
                              peer_ids=peers, joint_ready=joint,
                              C=None if p is None else p['c'], W=None if p is None else p['w'])
    return result

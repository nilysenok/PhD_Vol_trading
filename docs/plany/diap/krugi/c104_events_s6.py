"""Three frozen C104 VWAP reducers; no models, history loader or execution."""
import numpy as np
import pandas as pd
from c104_patterns import confirmed_extrema, compressed_update
from c104_event_core import (context_for, ready, event, finish,
                            daily_diagnostics, confirmation_map, pattern_record)


def anchored_value(b, first, last, prefixes=None):
    if prefixes is not None:
        value, volume, dates = prefixes
        previous = first-1 if first > 0 and dates[first-1] == dates[first] else None
        q = volume[last]-(volume[previous] if previous is not None else 0.)
        pv = value[last]-(value[previous] if previous is not None else 0.)
        return float(pv/q) if q > 0 else np.nan
    part = b.iloc[first:last+1]
    volume = float(part.vplus.sum())
    return float((part.typical*part.vplus).sum()/volume) if volume > 0 else np.nan


def anchor_pair(sequence, day, a):
    tail = sequence[-2:]
    if len(tail) == 2 and [x['kind'] for x in tail] == ['high', 'low']:
        if tail[0]['value']-tail[1]['value'] >= a*day.atr20:
            return [dict(x) for x in tail]
    return None


def anchor_events(ctx, name, a):
    b, extrema = ctx['bars'], confirmed_extrema(ctx['bars'], 1)
    prefixes = ((b.typical*b.vplus).groupby(b.den).cumsum().to_numpy(),
                b.vplus.groupby(b.den).cumsum().to_numpy(), b.den.to_numpy())
    lookup, events, patterns = confirmation_map(extrema), [], []
    for day, indices in b.groupby('den').indices.items():
        d, sequence, pair, armed, seen = ctx['days'].loc[day], [], None, None, False
        for i in indices:
            row = b.iloc[i]
            for item in lookup.get(int(i), []):
                action = compressed_update(sequence, item)
                patterns.append(pattern_record(i, sequence, action))
            if day.weekday() >= 5 or not ready(d):
                continue
            if pair is None:
                pair = anchor_pair(sequence, d, a)
                if pair is not None:
                    armed = int(i)
                    patterns.append(dict(bar=int(i), action='freeze_anchors',
                        centers=[x['center_bar'] for x in pair]))
            if pair is None or i <= armed or row.vplus <= 0 or seen:
                continue
            h, l = [int(x['center_bar']) for x in pair]
            before = max(anchored_value(b, h, i-1, prefixes), anchored_value(b, l, i-1, prefixes))
            current = max(anchored_value(b, h, i, prefixes), anchored_value(b, l, i, prefixes))
            if b.close.iloc[i-1] <= before and row.close > current:
                lower, target = pair[1]['value'], pair[0]['value']
                events.append(event(b, i, name, a, target, lower,
                    lower < row.close < target, 'dual_anchor', anchor_high=h,
                    anchor_low=l, confirmation_bar=armed, B_before=before, B=current))
                seen = True
    return finish(events, daily_diagnostics(ctx), extrema=extrema, patterns=patterns)


def volume_blocks(b, indices, quota):
    """Raw positive-volume tick-rule blocks, full original-bar overshoot."""
    blocks, previous, sign, total, signed = [], None, 0, 0., 0.
    first = None
    for i in indices:
        row = b.iloc[i]
        if row.vplus <= 0:
            continue
        if previous is not None and row.close != previous:
            sign = int(np.sign(row.close-previous))
        previous = float(row.close)
        first = int(i) if first is None else first
        total += float(row.vplus)
        signed += float(row.vplus)*sign
        if total >= quota:
            blocks.append(dict(first_bar=first, bar=int(i), volume=total,
                signed_volume=signed, I=signed/total, quota=quota, sigma_last=sign))
            total, signed, first = 0., 0., None
    return blocks


def flow_events(ctx, name, a):
    b, events, buckets = ctx['bars'], [], []
    for day, indices in b.groupby('den').indices.items():
        d = ctx['days'].loc[day]
        if not ready(d):
            continue
        blocks = volume_blocks(b, indices, .10*d.vol20)
        buckets.extend(blocks)
        if day.weekday() >= 5:
            continue
        for j in range(2, len(blocks)):
            left, middle, right = blocks[j-2:j+1]
            if left['I'] <= -a and abs(middle['I']) < a and right['I'] >= a:
                i = right['bar']
                value = ctx['vwap'][i]
                events.append(event(b, i, name, a, eligible=b.close.iloc[i] > value,
                    reason='flow_balance_purchase', block_ends=[x['bar'] for x in
                    (left, middle, right)], imbalances=[x['I'] for x in
                    (left, middle, right)], W=value))
                break
    return finish(events, daily_diagnostics(ctx), buckets=buckets)


def divergence(sequence, w, day, a):
    tail = sequence[-3:]
    if len(tail) != 3 or [x['kind'] for x in tail] != ['low', 'high', 'low']:
        return None
    l1, high, l2 = tail
    difference = w[l2['center_bar']]-w[l1['center_bar']]
    if l2['value'] < l1['value'] and difference >= a*day.atr20:
        return [dict(x) for x in tail]
    return None


def divergence_events(ctx, name, a):
    b, w = ctx['bars'], ctx['vwap']
    extrema = confirmed_extrema(b, 1)
    lookup, events, patterns = confirmation_map(extrema), [], []
    for day, indices in b.groupby('den').indices.items():
        d, sequence, fixed, armed, done = ctx['days'].loc[day], [], None, None, False
        for i in indices:
            row = b.iloc[i]
            for item in lookup.get(int(i), []):
                action = compressed_update(sequence, item)
                patterns.append(pattern_record(i, sequence, action))
            if day.weekday() >= 5 or not ready(d) or done:
                continue
            if fixed is None:
                fixed = divergence(sequence, w, d, a)
                if fixed is not None:
                    armed = int(i)
                    patterns.append(dict(bar=int(i), action='freeze_divergence',
                        centers=[x['center_bar'] for x in fixed]))
            if fixed is None or i <= armed:
                continue
            lower, high = fixed[2]['value'], fixed[1]['value']
            if row.vplus > 0 and row.close <= lower:
                patterns.append(dict(bar=int(i), action='cancel_lower'))
                done = True
            elif row.vplus > 0 and b.close.iloc[i-1] <= high < row.close:
                events.append(event(b, i, name, a, lower=lower,
                    eligible=row.close > w[i], reason='price_VWAP_divergence',
                    centers=[x['center_bar'] for x in fixed], confirmation_bar=armed,
                    W_low1=w[fixed[0]['center_bar']], W_low2=w[fixed[2]['center_bar']]))
                done = True
            if not done and i-armed >= 6:
                patterns.append(dict(bar=int(i), action='timeout_six'))
                done = True
    return finish(events, daily_diagnostics(ctx), extrema=extrema, patterns=patterns)


def generate(raw, name, parameter, context=None):
    ctx = context_for(raw, context)
    implementations = {'S6-1': anchor_events, 'S6-2': flow_events, 'S6-3': divergence_events}
    if name not in implementations:
        raise ValueError(f'Not a C104 S6 rule: {name}')
    return implementations[name](ctx, name, parameter)

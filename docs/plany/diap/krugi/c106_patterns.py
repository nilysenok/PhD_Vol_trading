"""Pure C106 IHS source events; arms are frozen at causal confirmation."""
import numpy as np
from c106_extrema import confirmed_extrema, compressed_update
from c106_inputs import ready
from c106_event_core import event, finish


def pattern_arm(sequence, ctx, name, day, bar):
    if len(sequence) < 5:
        return None
    last = sequence[-5:]
    if [x['kind'] for x in last] != ['low', 'high', 'low', 'high', 'low']:
        return None
    l1, h1, l2, h2, l3 = [x['value'] for x in last]
    values = np.array([l1, h1, l2, h2, l3])
    if not np.isfinite(values).all() or (values <= 0).any() or not (l2 < l1 and l2 < l3):
        return None
    midlow, midhigh = (l1+l3)/2., (h1+h2)/2.
    if max(abs(l1-midlow), abs(l3-midlow)) > .015*midlow:
        return None
    if max(abs(h1-midhigh), abs(h2-midhigh)) > .015*midhigh:
        return None
    boundary = max(h1, h2)
    head = int(last[2]['center_bar'])
    if name.startswith('S5'):
        target = float(day.P)
        valid = l2 < day.S1 <= min(l1, l3) and boundary < target
    else:
        target = float(ctx['vwap'][head])
        valid = ctx['positive_count'][head] >= 6 and boundary < target
    if not valid or not np.isfinite(target) or target <= 0:
        return None
    return dict(arm_bar=int(bar), B=boundary, stop=l2, target=target,
                centers=[int(x['center_bar']) for x in last], head_bar=head)


def generate_pattern(ctx, name, m):
    b = ctx['bars']
    extrema = confirmed_extrema(b, m)
    lookup = {}
    for row in extrema.to_dict('records'):
        lookup.setdefault(int(row['confirmation_bar']), []).append(row)
    events, journal = [], []
    close, volume = b.close.to_numpy(), b.vplus.to_numpy()
    for date, indices in b.groupby('den').indices.items():
        day = ctx['days'].loc[date]
        if not ready(day):
            continue
        sequence, arm, done, previous = [], None, False, None
        for i in indices:
            changed = False
            for item in lookup.get(int(i), []):
                action = compressed_update(sequence, item)
                changed |= action != 'ignore'
                journal.append(dict(bar=int(i), action=action,
                    centers=[x['center_bar'] for x in sequence[-5:]]))
            if volume[i] <= 0:
                continue
            if not done and arm is None and changed:
                arm = pattern_arm(sequence, ctx, name, day, i)
                if arm is not None:
                    journal.append(dict(bar=int(i), action='arm', **arm))
            if not done and arm is not None:
                if close[i] <= arm['stop']:
                    done = True
                    journal.append(dict(bar=int(i), action='cancel', **arm))
                elif i > arm['arm_bar'] and previous is not None and previous <= arm['B'] < close[i]:
                    events.append(event(ctx, i, name, m, arm['target'], arm['stop'],
                        arm['B'] < close[i] < arm['target'],
                        **{key: value for key, value in arm.items() if key not in ('target', 'stop')}))
                    done = True
            previous = close[i]
    return finish(ctx, name, m, events, extrema=extrema, patterns=journal)

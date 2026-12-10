"""Three frozen C104 Pivot event reducers. Pure, one already-normalized ticker."""
import numpy as np
import pandas as pd
from c104_patterns import confirmed_extrema, compressed_update, pnf_update
from c104_event_core import (context_for, ready, event, finish,
                            daily_diagnostics, confirmation_map, pattern_record)


def triangle(sequence, day, a):
    tail = sequence[-5:]
    if len(tail) != 5 or [x['kind'] for x in tail] != ['low', 'high', 'low', 'high', 'low']:
        return None
    l1, h1, l2, h2, l3 = tail
    rising = l1['value'] < l2['value'] < l3['value']
    near = abs(h1['value']-day.R1) <= a*day.atr20 and abs(h2['value']-day.R1) <= a*day.atr20
    if not rising or not near:
        return None
    return max(day.R1, h1['value'], h2['value']), l3['value'], tail


def triangle_events(ctx, name, a):
    b, days = ctx['bars'], ctx['days']
    extrema = confirmed_extrema(b, 1, standard=True)
    lookup = confirmation_map(extrema)
    events, patterns = [], []
    for day, indices in b.groupby('den').indices.items():
        d, sequence, previous, seen = days.loc[day], [], None, False
        for i in indices:
            row = b.iloc[i]
            if not (600 <= row.minute < 1140 and day.weekday() < 5):
                continue
            for item in lookup.get(int(i), []):
                action = compressed_update(sequence, item)
                patterns.append(pattern_record(i, sequence, action))
            match = triangle(sequence, d, a) if ready(d) else None
            if match is not None and previous is not None and row.vplus > 0 and not seen:
                barrier, lower, tail = match
                if b.close.iloc[previous] <= barrier < row.close:
                    accepted = lower < row.close < d.R2
                    events.append(event(b, i, name, a, d.R2, lower, accepted,
                        'triangle_R1', barrier=barrier,
                        centers=[int(x['center_bar']) for x in tail],
                        confirmations=[int(x['confirmation_bar']) for x in tail]))
                    seen = True
            previous = int(i)
    return finish(events, daily_diagnostics(ctx), extrema=extrema, patterns=patterns)


def pnf_events(ctx, name, reversal):
    b, events, journal = ctx['bars'], [], []
    for day, indices in b.groupby('den').indices.items():
        d, state, seen = ctx['days'].loc[day], {}, False
        if day.weekday() >= 5 or not ready(d):
            continue
        delta = .25*d.atr20
        for i in indices:
            row = b.iloc[i]
            if not 600 <= row.minute < 1140 or row.vplus <= 0:
                continue
            n = int(np.floor((row.close-d.P)/delta))
            state, down = pnf_update(state, n, int(reversal))
            journal.append(dict(bar=int(i), decision_time=row.decision_time,
                n=n, delta=delta, P=d.P, reversal_down=down, **state))
            passed = (state['direction'] == 'X' and state.get('last_X') is not None
                      and state['maxbox'] > state['last_X'] and row.close > d.R1)
            if passed and not seen:
                events.append(event(b, i, name, reversal, lower=d.S1,
                    reason='pnf_break', last_X=state['last_X'],
                    maxbox=state['maxbox'], delta=delta, P=d.P))
                seen = True
    return finish(events, daily_diagnostics(ctx), pnf=journal)


def swing_events(ctx, name, radius):
    b, events = ctx['bars'], []
    extrema = confirmed_extrema(b, int(radius), standard=False)
    for day, indices in b.groupby('den').indices.items():
        d, previous, seen = ctx['days'].loc[day], None, False
        if day.weekday() >= 5:
            continue
        for i in indices:
            row = b.iloc[i]
            if not 600 <= row.minute < 1140:
                continue
            crossed = previous is not None and b.close.iloc[previous] <= d.R1 < row.close
            if ready(d) and row.vplus > 0 and crossed and not seen:
                events.append(event(b, i, name, radius, lower=d.S1,
                    reason='R1_swing_stop', standard_previous_bar=previous))
                seen = True
            previous = int(i)
    return finish(events, daily_diagnostics(ctx), extrema=extrema)


def generate(raw, name, parameter, context=None):
    ctx = context_for(raw, context)
    implementations = {'S5-1': triangle_events, 'S5-2': pnf_events, 'S5-3': swing_events}
    if name not in implementations:
        raise ValueError(f'Not a C104 S5 rule: {name}')
    return implementations[name](ctx, name, parameter)

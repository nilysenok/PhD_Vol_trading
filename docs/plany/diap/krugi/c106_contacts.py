"""Pure frozen-zone contact automaton, with one branch per positive close."""
import numpy as np
from c106_inputs import ready
from c106_event_core import event, finish


def contact_step(state, count, close, lower, upper, k):
    if state == 'WAIT_ABOVE':
        return ('ARMED' if close > upper else state), count, False
    if state == 'ARMED':
        return ('CANCELLED' if close <= lower else 'INSIDE' if close <= upper else state), count, False
    if state == 'INSIDE':
        if close <= lower:
            return 'CANCELLED', count, False
        if close >= upper:
            count += 1
            return ('EVENT' if count == k else 'ARMED' if close > upper else 'WAIT_ABOVE'), count, count == k
    return state, count, False


def initialize(ctx, name, day, bar):
    gamma = float(ctx['gamma'][bar])
    if not ready(day) or not np.isfinite(gamma) or gamma <= 0:
        return None
    if name.startswith('S5'):
        center, target = float(day.P), float(day.R1)
    else:
        if ctx['positive_count'][bar] < 6:
            return None
        center = float(ctx['vwap'][bar])
        target = center+3*gamma
    lower, upper = center-gamma, center+gamma
    if not np.isfinite([center, lower, upper, target]).all() or not 0 < lower < upper < target:
        return None
    return dict(Z=center, lower=lower, upper=upper, target=target, gamma=gamma)


def generate_contacts(ctx, name, k):
    b = ctx['bars']
    close, volume = b.close.to_numpy(), b.vplus.to_numpy()
    events, journal = [], []
    for date, indices in b.groupby('den').indices.items():
        day = ctx['days'].loc[date]
        zone, state, count = None, 'WAIT_ABOVE', 0
        for i in indices:
            if volume[i] <= 0:
                continue
            if zone is None:
                zone = initialize(ctx, name, day, i)
                if zone is not None:
                    journal.append(dict(bar=int(i), action='initialize', state=state, count=0, **zone))
                continue
            old = state
            state, count, hit = contact_step(state, count, close[i], zone['lower'], zone['upper'], k)
            journal.append(dict(bar=int(i), action='transition', previous_state=old,
                                state=state, count=count, **zone))
            if hit:
                events.append(event(ctx, i, name, k, zone['target'], zone['lower'],
                    zone['upper'] <= close[i] < zone['target'], Z=zone['Z'], gamma=zone['gamma']))
    return finish(ctx, name, k, events, contacts=journal)

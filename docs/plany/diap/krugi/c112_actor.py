"""C112 scalar causal actor. No source generation, models, teachers or books."""
import numpy as np
import pandas as pd
from c112_spec import deadline, window

TEN = pd.Timedelta(minutes=10)


def domain(raw, i, source_id=None):
    row = raw.iloc[i]
    o, h, low, c, volume = (float(row[k]) for k in ('open', 'high', 'low', 'close', 'volume'))
    if (not np.isfinite([o, h, low, c, volume]).all() or min(o, h, low, c) <= 0
            or volume < 0 or h < max(o, c) or low > min(o, c) or h < low):
        raise ValueError(f'DOMAIN_ERROR source_id={source_id} bar={i} time={row.vremya}')
    return o, h, low, c, volume


def decision(state, i, stamp, phase, action, reason, *, predicate=None, **values):
    owner = state['owner']
    source_id = None if owner is None else owner['source_id']
    row = dict(source_id=source_id, source_bar=None if owner is None else owner['source_bar'],
        source_time=None if owner is None else owner['source_time'],
        acceptance_bar=None if owner is None else owner.get('acceptance_bar'),
        acceptance_time=None if owner is None else owner.get('acceptance_time'),
        bar=int(i), decision_time=stamp, phase=phase, policy_id=state['op']['policy_id'],
        mode=state['op']['mode'], variant=state['op']['variant'], action=action, reason=reason,
        predicate=predicate, B=None, D=None, observed_low=None, observed_close=None,
        L_star=None if owner is None else owner['L_star'])
    row.update(values)
    row['decision_id'] = f"{row['policy_id']}|{state['ticker']}|{i}|{phase}|{action}|{row['source_id']}"
    state['decisions'].append(row)


def cancel(state, i, stamp, reason):
    decision(state, i, stamp, 'open', 'cancel', reason, predicate=False)
    state.update(wait=None, pending=None, owner=None, stage='CANCELLED', expired=True, expiry_reason=reason)


def fill(state, raw, i, target, reason):
    stamp, price = pd.Timestamp(raw.vremya.iloc[i]), float(raw.open.iloc[i])
    if not np.isfinite(price) or price <= 0:
        raise ValueError('C112 actual execution open invalid')
    owner = state['current']
    row = {key: owner[key] for key in ('source_id', 'source_bar', 'source_time',
        'acceptance_bar', 'acceptance_time', 'policy_id', 'mode', 'variant', 'campaign', 'cap')}
    row.update(bar=int(i), timestamp=stamp, old_x=state['x'], x=float(target),
        delta_x=float(target-state['x']), fee=.0005*abs(target-state['x']), price=price, reason=reason)
    state['ledger'].append(row)
    state['x'] = float(target)
    if target == 0:
        owner.update(exit_bar=int(i), exit=stamp, exit_reason=reason, status='closed')
        state.update(current=None, owner=None, closed_day=stamp.normalize(), stage='DONE')


def open_bar(state, raw, i):
    stamp = pd.Timestamp(raw.vremya.iloc[i])
    day, op = stamp.normalize(), state['op']
    state.update(expired=False, expiry_reason=None, positive=None, followup_bar=None)
    current, pending = state['current'], state['pending']
    if current is not None and stamp >= current['cap']:
        fill(state, raw, i, 0, 'cap')
        state['pending'] = None
    elif pending is not None:
        if i != pending['bar']+1 or stamp < pending['decision_time']:
            raise ValueError('C112 intent missed next observed own open')
        owner = state['owner']
        free = state['x'] == 0 and (state['closed_day'] is None or day > state['closed_day'])
        allowed = (free and day == owner['source_date'] and day.year >= 2015
            and stamp < day+pd.Timedelta(hours=18) and not bool(raw.zapret_div.iloc[i]))
        if allowed:
            campaign = dict(owner, campaign=len(state['campaigns'])+1, entry_bar=int(i),
                entry=stamp, exit_bar=None, exit=None, exit_reason=None, status='open',
                cap=deadline(stamp, op['strategy']))
            state['campaigns'].append(campaign)
            state.update(current=campaign, stage='OPEN')
            fill(state, raw, i, 1, 'entry')
        else:
            cancel(state, i, stamp, 'fill_guard')
        state['pending'] = None
    wait = state['wait']
    if wait is not None and (day != wait['source_date'] or not window(stamp, op['strategy'])
                             or stamp >= day+pd.Timedelta(hours=18)):
        cancel(state, i, stamp, 'wait_clock_expiry')
    if state['day'] != day:
        if state['x'] == 0 and state['pending'] is None and state['wait'] is None:
            state.update(owner=None, stage='FLAT')
        state['day'] = day


def intent(state, i, stamp):
    owner = state['owner']
    wait = state['wait']
    owner.update(acceptance_bar=int(i), acceptance_time=stamp,
        retest_count=0 if wait is None else wait['count'],
        retested=False if wait is None else wait['retested'])
    state['pending'] = dict(bar=int(i), decision_time=stamp)
    state.update(wait=None, stage='PENDING')
    row = {key: owner[key] for key in ('source_id', 'source_bar', 'source_time',
        'acceptance_bar', 'acceptance_time', 'policy_id', 'mode', 'variant')}
    state['instructions'].append(dict(row, bar=int(i), decision_time=stamp, target=1, reason='entry'))


def shape(state, raw, i, stamp):
    o, h, low, c, _ = domain(raw, i, state['owner']['source_id'])
    body, clv = c-o, (c-low)-(h-c)
    variant = state['op']['variant']
    yes = (body > 0 or variant == 'CLV_ONLY') and (clv > 0 or variant == 'BODY_ONLY')
    decision(state, i, stamp, 'close', 'shape', 'accepted' if yes else 'shape_reject',
             predicate=bool(yes), B=body, D=clv, observed_low=low, observed_close=c)
    if yes:
        intent(state, i, stamp)
    else:
        state.update(stage='REJECTED', owner=None)


def source_close(state, raw, i, event, stamp):
    o, h, low, c, volume = domain(raw, i, event['source_id'])
    op, day = state['op'], pd.Timestamp(event['signal_date'])
    if pd.Timestamp(event['signal_start']) != pd.Timestamp(raw.vremya.iloc[i]) or pd.Timestamp(event['signal_time']) != stamp:
        raise ValueError('C112 source timestamp/index mismatch')
    free = state['x'] == 0 and (state['closed_day'] is None or day > state['closed_day'])
    owner = dict(event, policy_id=op['policy_id'], mode=op['mode'], variant=op['variant'],
        source_bar=int(i), source_time=stamp, source_date=day, acceptance_bar=None, acceptance_time=None)
    ready = bool(event['admission_ready']) and free and day.year >= 2015
    freeze = dict(owner, source_open=o, source_high=h, source_low=low, source_close=c,
        source_volume=volume, frozen_level=float(event['L_star']), domain_checked=True,
        actual_free=bool(free), window_ready=bool(window(raw.vremya.iloc[i], op['strategy'])),
        source_status='eligible' if ready else 'blocked')
    state['source_freeze'].append(freeze)
    decision(state, i, stamp, 'close', 'source', 'eligible' if ready else 'source_guard',
        predicate=bool(ready), source_id=owner['source_id'], source_bar=int(i), source_time=stamp,
        acceptance_bar=None, acceptance_time=None, L_star=owner['L_star'])
    state['positive'] = bool(volume > 0)
    if not ready:
        return
    state['owner'] = owner
    if op['mechanism'] == 1:
        shape(state, raw, i, stamp)
    elif op['mechanism'] == 2 and op['k'] == 0:
        intent(state, i, stamp)
    else:
        state['wait'] = dict(source_date=day, count=0, retested=op['r'] == 0)
        state['stage'] = 'WAIT_EXTRA' if op['mechanism'] == 2 else ('RETESTED' if op['r'] == 0 else 'WAIT_RETEST')


def followup_close(state, raw, i, stamp):
    wait, owner, op = state['wait'], state['owner'], state['op']
    if wait is None:
        return
    start = pd.Timestamp(raw.vremya.iloc[i])
    if (start.normalize() != owner['source_date'] or not window(start, op['strategy'])
            or stamp >= start.normalize()+pd.Timedelta(hours=18)):
        cancel(state, i, stamp, 'followup_clock')
        return
    _, _, low, c, volume = domain(raw, i, owner['source_id'])
    state['positive'] = bool(volume > 0)
    state['followup_bar'] = int(i)
    level = float(owner['L_star'])
    if op['mechanism'] == 2:
        yes = bool(volume > 0 and low >= level)
        decision(state, i, stamp, 'close', 'fullbar', 'held' if yes else 'fullbar_cancel',
            predicate=yes, observed_low=low, observed_close=c)
        if not yes:
            state.update(wait=None, owner=None, stage='CANCELLED')
        else:
            wait['count'] += 1
            if wait['count'] == op['k']:
                intent(state, i, stamp)
    elif volume == 0:
        decision(state, i, stamp, 'close', 'retest', 'v0_skip', predicate=False, observed_close=c)
    elif wait['retested']:
        yes = bool(c > level)
        decision(state, i, stamp, 'close', 'reclaim', 'accepted' if yes else 'below', predicate=yes, observed_close=c)
        if yes:
            intent(state, i, stamp)
    else:
        yes = bool(c <= level)
        wait['count'] = wait['count']+1 if yes else 0
        wait['retested'] = wait['count'] >= op['r']
        state['stage'] = 'RETESTED' if wait['retested'] else 'WAIT_RETEST'
        decision(state, i, stamp, 'close', 'retest', 'touched' if yes else 'above', predicate=yes, observed_close=c)

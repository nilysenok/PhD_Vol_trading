"""Pure joint participation/UNION/div/netting reducers; never reads prices."""
import copy
import math
import pandas as pd


def initial_state():
    return dict(x=0., participants={1: None, 2: None}, union_day=None,
                first_union_time=None, blocked_day=None)


def validate_alpha(alpha):
    if set(alpha) != {0, 1, 2}:
        raise ValueError('Three explicit E0/E1/E2 alpha weights required')
    if any(not math.isfinite(float(x)) or x < 0 for x in alpha.values()):
        raise ValueError('Invalid alpha; no clipping or renormalization')
    if alpha[1]+alpha[2] > 1:
        raise ValueError('Risky alpha sum exceeds one')


def admit_intents(state, event_batch, alpha, time):
    validate_alpha(alpha)
    state = copy.deepcopy(state)
    time, journal = pd.Timestamp(time), []
    batch = [dict(x) for x in event_batch if x.get('potential', True)]
    days = {pd.Timestamp(x.get('signal_date', time-pd.Timedelta(minutes=10))).normalize()
            for x in batch}
    if len(days) > 1:
        raise ValueError('Atomic UNION batch must have one raw signal date')
    day = next(iter(days), time.normalize())
    experts = [x['expert'] for x in batch]
    if len(experts) != len(set(experts)) or any(x not in (1, 2) for x in experts):
        raise ValueError('One atomic potential event per expert required')
    first = state['union_day'] != day and bool(batch)
    if first:
        state.update(union_day=day, first_union_time=time)
    intents = {1: False, 2: False}
    for row in sorted(batch, key=lambda x: x['expert']):
        expert = row['expert']
        valid = (day.year >= 2015 and state['blocked_day'] != time.normalize() and (state['x'] > 0 or first)
                 and bool(row.get('entry_eligible', False)) and alpha[expert] > 0)
        intents[expert] = bool(valid)
        journal.append(dict(timestamp=time, expert=expert, campaign_id=row['campaign_id'],
            action='intent' if valid else 'intent_rejected', first_union=first,
            occupied=state['x'] > 0, admission_intent=bool(valid)))
    return dict(state=state, intents=intents, journal=journal)


def actual_entry_guards(row, time):
    required = {'signal_start', 'signal_date', 'cap', 'positive_signal', 'entry_eligible'}
    if not required.issubset(row):
        raise ValueError('New participation lacks original signal/common guard evidence')
    start, date = pd.Timestamp(row['signal_start']), pd.Timestamp(row['signal_date']).normalize()
    minute = start.hour*60+start.minute
    return bool(row['positive_signal'] and row['entry_eligible'] and date.weekday() < 5
        and start.normalize() == date and time.normalize() == date
        and 660 <= minute <= 1070 and time >= start+pd.Timedelta(minutes=10)
        and time < pd.Timestamp(row['cap']))


def proposed_participants(state, directives, alpha, time):
    participants, added, positions = dict(state['participants']), set(), {}
    journal = []
    for row in sorted(directives, key=lambda x: x['expert']):
        expert, campaign = row['expert'], row.get('campaign_id')
        raw_position = row['position']
        if expert not in (1, 2) or raw_position not in (0, 1):
            raise ValueError('Invalid expert directive')
        position = int(raw_position)
        positions[expert] = position
        if position == 0 and bool(row.get('executed', False)):
            participants[expert] = None
        if position and participants[expert] not in (None, campaign):
            raise ValueError('Participating campaign changed without executed reset')
        new = row['kind'] == 'ENTRY' and bool(row.get('executed', False))
        entry = row.get('entry_time')
        eligible = (new and bool(row.get('admission_intent', False))
            and state['blocked_day'] != time.normalize() and entry is not None
            and pd.Timestamp(entry) == time and time.year >= 2015 and alpha[expert] > 0
            and actual_entry_guards(row, time))
        if position and eligible:
            participants[expert] = campaign
            added.add(expert)
        journal.append(dict(timestamp=time, expert=expert, campaign_id=campaign,
                            action='new_participation' if eligible else 'directive',
                            participated=participants[expert] == campaign and position == 1))
    return participants, added, positions, journal


def target_for(participants, positions, alpha):
    value = 0.
    for expert in (1, 2):
        if participants[expert] is not None:
            if expert not in positions:
                raise ValueError('Active participant needs explicit HOLD/EXIT directive')
            value += alpha[expert]*positions[expert]
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Actual target exposure invariant failed')
    return value


def open_transition(state, directives, alpha, time, div_ban=False, cap_due=False):
    validate_alpha(alpha)
    state = copy.deepcopy(state)
    time, old = pd.Timestamp(time), float(state['x'])
    if cap_due:
        state['participants'] = {1: None, 2: None}
        state['x'] = 0.
        if old > 0:
            state['blocked_day'] = time.normalize()
        return dict(state=state, target=0., turnover=abs(old),
                    journal=[dict(timestamp=time, action='actual_cap', old_x=old, x=0.)])
    if not directives:
        return dict(state=state, target=old, turnover=0., journal=[])
    if len({x['expert'] for x in directives}) != len(directives):
        raise ValueError('Duplicate expert in open batch')
    participants, added, positions, journal = proposed_participants(state, directives, alpha, time)
    target = target_for(participants, positions, alpha)
    if div_ban and target > old:
        for expert in added:
            participants[expert] = None
        target = target_for(participants, positions, alpha)
        journal.append(dict(timestamp=time, action='div_reject_new_participation',
                            rejected_experts=sorted(added)))
        if target > old:
            raise ValueError('Forbidden existing-contribution increase on div date')
    state.update(x=target, participants=participants)
    if old > 0 and target == 0:
        state.update(participants={1: None, 2: None}, blocked_day=time.normalize())
    return dict(state=state, target=target, turnover=abs(target-old), journal=journal)

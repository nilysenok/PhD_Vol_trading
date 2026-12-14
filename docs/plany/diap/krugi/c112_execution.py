"""Independent C112 acceptance/next-open actor; fit0 and teacher0 enforced."""
import numpy as np
import pandas as pd
from c112_spec import specification
from c112_source import EVENT_COLUMNS
from c112_persistence import frame, empty_models
from c112_actor import open_bar, source_close, followup_close

LEDGER = ['bar', 'timestamp', 'old_x', 'x', 'delta_x', 'fee', 'price', 'source_id',
    'source_bar', 'source_time', 'acceptance_bar', 'acceptance_time', 'policy_id',
    'reason', 'campaign', 'cap', 'mode', 'variant']
DECISIONS = ['decision_id', 'source_id', 'source_bar', 'source_time', 'acceptance_bar',
    'acceptance_time', 'bar', 'decision_time', 'phase', 'policy_id', 'mode', 'variant',
    'action', 'reason', 'predicate', 'B', 'D', 'observed_low', 'observed_close', 'L_star']
WAITING = ['bar', 'bar_start', 'decision_time', 'current_date', 'source_date', 'source_id',
    'policy_id', 'state_before', 'state_after', 'followup_bar', 'positive', 'expired',
    'expiry_reason', 'count', 'retested', 'pending', 'position']
INSTRUCTIONS = ['source_id', 'source_bar', 'source_time', 'acceptance_bar', 'acceptance_time',
    'policy_id', 'mode', 'variant', 'bar', 'decision_time', 'target', 'reason']
FREEZE = list(EVENT_COLUMNS)+['policy_id', 'mode', 'variant', 'source_bar', 'source_time',
    'source_date', 'acceptance_bar', 'acceptance_time', 'source_open', 'source_high',
    'source_low', 'source_close', 'source_volume', 'frozen_level', 'domain_checked',
    'actual_free', 'window_ready', 'source_status']
CAMPAIGNS = list(EVENT_COLUMNS)+['policy_id', 'mode', 'variant', 'source_bar', 'source_time',
    'source_date', 'acceptance_bar', 'acceptance_time', 'campaign', 'entry_bar', 'entry',
    'exit_bar', 'exit', 'exit_reason', 'status', 'cap', 'retest_count', 'retested']


def initial(raw, op, ticker):
    return dict(op=op, ticker=ticker, day=None, x=0., owner=None, current=None, wait=None,
        pending=None, closed_day=None, stage='FLAT', expired=False, expiry_reason=None,
        positive=None, followup_bar=None, ledger=[], decisions=[], source_freeze=[], instructions=[], campaigns=[],
        waiting=[], positions=[], position=np.zeros(len(raw), dtype=np.float64))


def close_trace(state, raw, i, before):
    owner, wait = state['owner'], state['wait']
    stamp = pd.Timestamp(raw.vremya.iloc[i])+pd.Timedelta(minutes=10)
    row = dict(bar=int(i), bar_start=pd.Timestamp(raw.vremya.iloc[i]), decision_time=stamp,
        current_date=pd.Timestamp(raw.vremya.iloc[i]).normalize(),
        source_date=None if owner is None else owner['source_date'],
        source_id=None if owner is None else owner['source_id'], policy_id=state['op']['policy_id'],
        state_before=before, state_after=state['stage'],
        followup_bar=state['followup_bar'],
        positive=state['positive'], expired=state['expired'], expiry_reason=state['expiry_reason'],
        count=wait['count'] if wait is not None else (0 if owner is None else owner.get('retest_count', 0)),
        retested=wait['retested'] if wait is not None else (False if owner is None else owner.get('retested', False)),
        pending=state['pending'] is not None, position=state['x'])
    state['waiting'].append(row)
    state['position'][i] = state['x']
    state['positions'].append(dict(bar=int(i), timestamp=pd.Timestamp(raw.vremya.iloc[i]),
        position=state['x'], campaign=0 if state['current'] is None else state['current']['campaign'],
        pending_after_close=0 if state['pending'] is None else 1))


def validate(raw, generated):
    times = pd.DatetimeIndex(raw.vremya)
    if times.hasnans or (len(times) > 1 and (np.diff(times.asi8) < 600000000000).any()):
        raise ValueError('C112 raw bars overlap/unsorted/undefined')
    events = generated['events']
    if events.source_id.duplicated().any() or events.signal_date.duplicated().any():
        raise ValueError('C112 immutable physical source quota duplicated')
    indexed = {}
    for row in events.to_dict('records'):
        bar = row['bar']
        if isinstance(bar, (bool, np.bool_)) or not isinstance(bar, (int, np.integer)) or not 0 <= bar < len(raw):
            raise ValueError('C112 source bar index changed/coerced')
        indexed[int(bar)] = row
    return indexed


def publication(state, generated):
    return dict(position=state['position'],
        positions=frame(state['positions'], ['bar', 'timestamp', 'position', 'campaign', 'pending_after_close']),
        events=generated['events'].copy(), source_freeze=frame(state['source_freeze'], FREEZE),
        waiting=frame(state['waiting'], WAITING), decisions=frame(state['decisions'], DECISIONS),
        ledger=frame(state['ledger'], LEDGER), executions=frame(state['ledger'], LEDGER),
        campaigns=frame(state['campaigns'], CAMPAIGNS),
        modes=frame(state['campaigns'], ['source_id', 'policy_id', 'mode', 'variant',
            'source_bar', 'source_time', 'acceptance_bar', 'acceptance_time', 'entry_bar', 'entry', 'cap']),
        instructions=frame(state['instructions'], INSTRUCTIONS), model_states=empty_models())


def simulate(context, generated, centre, models=None, start_year=2015, *, variant=None):
    if models is not None or start_year != 2015:
        raise ValueError('C112 has no model/teacher/warmup actual policy')
    op, raw = specification(centre, variant), context['bars']
    indexed = validate(raw, generated)
    state = initial(raw, op, context['ticker'])
    try:
        for i in range(len(raw)):
            open_bar(state, raw, i)
            before = state['stage']
            stamp = pd.Timestamp(raw.vremya.iloc[i])+pd.Timedelta(minutes=10)
            if i in indexed:
                source_close(state, raw, i, indexed[i], stamp)
            elif state['wait'] is not None:
                followup_close(state, raw, i, stamp)
            close_trace(state, raw, i, before)
    except BaseException as error:
        error.c112_partial = publication(state, generated)
        raise
    return publication(state, generated)

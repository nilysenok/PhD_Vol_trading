"""Pure next-own-open C110 executor, no loader or fitting on import/call."""
import numpy as np
import pandas as pd
from c110_models import predict
from c110_persistence import frame
from c110_spec import centre as specification, deadline

TEN, DAY = 600000000000, 86400000000000
LEDGER_COLUMNS = ['bar', 'timestamp', 'old_x', 'x', 'delta_x', 'fee', 'price',
    'source_id', 'reason', 'campaign', 'cap', 'mode', 'model_id', 'V', 'S',
    'accepted', 'clock_start_date']
DECISION_COLUMNS = ['source_id', 'bar', 'decision_time', 'action', 'admission_ready',
    'selected', 'reason', 'mode', 'model_id', 'cutoff', 'FY', 'FU', 'numerator', 'denominator']
CLOCK_COLUMNS = ['source_id', 'bar', 'decision_time', 'V', 'S', 'accepted',
    'acceptance_bar', 'clock_start_date', 'pending', 'cap', 'old_x', 'new_x']
MODE_COLUMNS = ['source_id', 'entry_bar', 'timestamp', 'mode', 'model_id', 'cutoff', 'cap']
INSTRUCTION_COLUMNS = ['source_id', 'target', 'bar', 'decision_time', 'reason',
                       'mode', 'model_id', 'cutoff']


def arrays(raw):
    times = pd.DatetimeIndex(raw.vremya).asi8
    if len(times) > 1 and (np.diff(times) < TEN).any():
        raise ValueError('Execution bars overlap or are unsorted')
    return dict(time=times, day=(times//DAY)*DAY, open=raw.open.to_numpy(float),
        close=raw.close.to_numpy(float), volume=raw.volume.to_numpy(float),
        typical=((raw.high.to_numpy(float)+raw.low.to_numpy(float))+raw.close.to_numpy(float))/3.,
        ban=raw.zapret_div.to_numpy(bool) if 'zapret_div' in raw else np.zeros(len(raw), bool))


def state_for(length):
    return dict(x=0., current=None, pending=None, closed_day=None, campaigns=[],
                ledger=[], decisions=[], clock=[], modes=[], position=np.zeros(length),
                campaign_ids=np.zeros(length, np.int64), pending_codes=np.zeros(length, np.int8),
                instructions=[])


def fill(state, data, i, target, reason):
    current = state['current']
    stamp = pd.Timestamp(int(data['time'][i]))
    if not np.isfinite(data['open'][i]) or data['open'][i] <= 0:
        raise ValueError('Executed open price corrupt/nonfinite')
    state['ledger'].append(dict(bar=int(i), timestamp=stamp, old_x=state['x'], x=float(target),
        delta_x=float(target-state['x']), fee=.0005*abs(target-state['x']),
        price=float(data['open'][i]), source_id=current['source_id'], reason=reason,
        campaign=current['campaign'], cap=current['cap'], mode=current['mode'],
        model_id=current['model_id'], V=current['V'], S=current['S'],
        accepted=current['accepted'], clock_start_date=current['clock_start_date']))
    state['x'] = float(target)
    if target == 0:
        current.update(exit_bar=int(i), exit=stamp, exit_reason=reason, status='closed')
        state.update(current=None, closed_day=int(data['day'][i]))


def entry_allowed(data, i, pending, start_year):
    row = pending['event']
    signal_date = pd.Timestamp(row['signal_date']).value
    return (i == int(row['bar'])+1 and data['time'][i] >= pd.Timestamp(row['signal_time']).value
        and data['day'][i] == signal_date and pd.Timestamp(int(data['day'][i])).year >= start_year
        and data['time'][i] < signal_date+18*3600000000000 and not data['ban'][i])


def open_bar(state, data, i, op, start_year):
    current, pending = state['current'], state['pending']
    time, day = int(data['time'][i]), int(data['day'][i])
    if current is not None and time >= current['cap'].value:
        fill(state, data, i, 0., 'cap')
    elif pending is not None:
        if i != pending['bar']+1 or time < pending['decision_time'].value:
            raise ValueError('Instruction must fill next available own open')
        if pending['target'] == 0 and state['x'] > 0:
            fill(state, data, i, 0., pending['reason'])
        elif pending['target'] == 1 and state['x'] == 0:
            if state['closed_day'] != day and entry_allowed(data, i, pending, start_year):
                row = pending['event']
                current = dict(row, campaign=len(state['campaigns'])+1,
                    entry_bar=int(i), entry=pd.Timestamp(time), status='open',
                    cap=deadline(pd.Timestamp(time), op['strategy'], op['mechanism']),
                    mode=pending['score']['mode'], model_id=pending['model_id'],
                    model_cutoff=pending['model_cutoff'], V=0., S=0., accepted=False,
                    clock_start_date=None, acceptance_bar=None)
                state['current'] = current
                state['campaigns'].append(current)
                state['modes'].append(dict(source_id=row['source_id'], entry_bar=i,
                    timestamp=pd.Timestamp(time), mode=current['mode'], model_id=current['model_id'],
                    cutoff=current['model_cutoff'], cap=current['cap']))
                fill(state, data, i, 1., 'entry')
            else:
                state['decisions'].append(dict(source_id=pending['event']['source_id'],
                    bar=int(i), decision_time=pd.Timestamp(time), action='unexecuted',
                    reason='fill_guard', admission_ready=False))
    state['pending'] = None
    current = state['current']
    if current is not None and op['mechanism'] == 3 and day > pd.Timestamp(current['entry']).normalize().value:
        if current['clock_start_date'] is None:
            current['clock_start_date'] = pd.Timestamp(day)
    state['position'][i] = state['x']
    state['campaign_ids'][i] = 0 if current is None else current['campaign']


def clock_close(state, data, i, fraction):
    current = state['current']
    if current is None:
        return
    stamp = pd.Timestamp(int(data['time'][i])+TEN)
    reason = None
    started = current['clock_start_date'] is not None
    if started and not np.isfinite([data['volume'][i], data['typical'][i], data['close'][i]]).all():
        raise ValueError('Defined postentry clock observation corrupt/nonfinite')
    if started and data['volume'][i] > 0:
        v, p = float(data['volume'][i]), float(data['typical'][i])
        current['V'] += v
        current['S'] += p*v
        vtotal, total, price = current['V'], current['S'], float(data['close'][i])
        if not np.isfinite([vtotal, total, p, price]).all() or vtotal <= 0:
            raise ValueError('Defined volume clock corrupt/nonfinite')
        q = fraction*float(current['Q0'])
        if current['accepted']:
            reason = 'failure' if price < current['L_star'] else 'volume_release' if vtotal >= 2*q else None
        elif vtotal >= q:
            accepted = price >= current['L_star'] and total/vtotal >= current['L_star']
            if accepted:
                current['accepted'], current['acceptance_bar'] = True, int(i)
            else:
                reason = 'acceptance_failure'
    if reason is not None:
        state['pending'] = dict(target=0, bar=int(i), decision_time=stamp, reason=reason)
        state['instructions'].append(dict(source_id=current['source_id'], target=0,
            bar=int(i), decision_time=stamp, reason=reason, model_id=current['model_id']))
    state['clock'].append(dict(source_id=current['source_id'], bar=int(i), decision_time=stamp,
        V=current['V'], S=current['S'], accepted=current['accepted'],
        acceptance_bar=current['acceptance_bar'], clock_start_date=current['clock_start_date'],
        pending=reason, cap=current['cap'], old_x=state['x'], new_x=state['x']))


def signal_close(state, event, op, models, start_year):
    time = pd.Timestamp(event['signal_time'])
    year = pd.Timestamp(event['signal_date']).year
    score, model_id, cutoff = None, None, None
    reason = event.get('reason', 'ready')
    eligible = bool(event['admission_ready'])
    if year < start_year:
        eligible, reason = False, 'warmup'
    elif state['x'] > 0 or state['closed_day'] == pd.Timestamp(event['signal_date']).value:
        eligible, reason = False, 'occupied_or_closed_day'
    if eligible:
        if op['mechanism'] == 3:
            score = dict(mode='DETERMINISTIC', admitted=True, FY=None, FU=None,
                         numerator=None, denominator=None)
        elif op['mechanism'] == 0:
            score = dict(mode='B0', admitted=True, FY=None, FU=None, numerator=None, denominator=None)
        else:
            if models is None or year not in models:
                raise ValueError('Missing explicit current-year model state; not implicit cold')
            snapshot = models[year]
            score = predict(snapshot, event)
            model_id, cutoff = snapshot['model_id'], snapshot['cutoff']
        eligible = bool(score['admitted'])
        reason = 'selected' if eligible else 'model_reject'
    row = dict(source_id=event['source_id'], bar=int(event['bar']), decision_time=time,
        action='source', admission_ready=bool(event['admission_ready']), selected=eligible,
        reason=reason, mode=None if score is None else score['mode'],
        model_id=model_id, cutoff=cutoff)
    if score is not None:
        row.update({key: score[key] for key in ('FY', 'FU', 'numerator', 'denominator')})
    state['decisions'].append(row)
    if eligible:
        state['pending'] = dict(target=1, bar=int(event['bar']), decision_time=time,
            reason='entry', event=dict(event), score=score, model_id=model_id, model_cutoff=cutoff)
        state['instructions'].append(dict(source_id=event['source_id'], target=1,
            bar=int(event['bar']), decision_time=time, reason='entry', mode=score['mode'],
            model_id=model_id, cutoff=cutoff))


def simulate(context, generated, centre, models=None, start_year=2015, *, volume_fraction=.10):
    if centre in ('B0-S5', 'B0-S6'):
        op = dict(strategy=centre[-2:], mechanism=0)
    else:
        op = specification(centre)
    if start_year not in (2014, 2015) or volume_fraction not in (.05, .10, .20):
        raise ValueError('Unknown execution warmup/fixed parameter')
    raw, events = context['bars'], generated['events']
    if events.source_id.duplicated().any() or events.signal_date.duplicated().any():
        raise ValueError('Source ID/date must be unique before execution')
    indexed = {int(row['bar']): row for row in events.to_dict('records')}
    data, state = arrays(raw), state_for(len(raw))
    for i in range(len(raw)):
        open_bar(state, data, i, op, start_year)
        if op['mechanism'] == 3:
            clock_close(state, data, i, volume_fraction)
        if i in indexed:
            signal_close(state, indexed[i], op, models, start_year)
        pending = state['pending']
        state['pending_codes'][i] = 0 if pending is None else (1 if pending['target'] == 1 else -1)
    positions = pd.DataFrame(dict(bar=np.arange(len(raw)), timestamp=raw.vremya.to_numpy(),
        position=state['position'], campaign=state['campaign_ids'], pending_after_close=state['pending_codes']))
    campaign_columns = list(events.columns)+['campaign', 'entry_bar', 'entry', 'status',
        'cap', 'mode', 'model_id', 'model_cutoff', 'V', 'S', 'accepted',
        'clock_start_date', 'acceptance_bar', 'exit_bar', 'exit', 'exit_reason']
    return dict(position=state['position'], positions=positions,
        decisions=frame(state['decisions'], DECISION_COLUMNS), ledger=frame(state['ledger'], LEDGER_COLUMNS),
        executions=frame(state['ledger'], LEDGER_COLUMNS), campaigns=frame(state['campaigns'], campaign_columns),
        clock=frame(state['clock'], CLOCK_COLUMNS), modes=frame(state['modes'], MODE_COLUMNS), events=events.copy(),
        instructions=frame(state['instructions'], INSTRUCTION_COLUMNS))

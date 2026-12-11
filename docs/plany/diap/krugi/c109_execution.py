"""Pointwise C109 binary campaigns on own observed opens/closed bars."""
import numpy as np
import pandas as pd
from c107_execution import arrays, deadline, TEN
from c109_models import predict_integer, bin_features
from c109_ridge import predict_ridge
from c109_training import asof_bundle
from c109_spec import group_for, parameter_for


def bins_for(row):
    if all(f'b{i}' in row for i in range(8)):
        return np.asarray([[row[f'b{i}'] for i in range(8)]])
    return bin_features(np.asarray([[row[f'x{i}'] for i in range(8)]], dtype=float))


def predicted(bundle, row):
    bins = bins_for(row)
    scores = {}
    for head, model in bundle['models'].items():
        if model is None:
            raise ValueError('Valid bundle lacks its required model snapshot')
        score = predict_ridge(model, bins) if model['kind'] == 'ridge' else predict_integer(model, bins)
        scores[head] = score[0]
    return scores


def accepted(name, scores, parameter, ablation):
    if name.endswith('-2'):
        return scores['return'] > 150000 and (ablation or scores['utility'] > parameter)
    return scores['return'] > (parameter if name.endswith('-3') else 150000)


def fresh_entry(array, index, item, blocked_day, bans):
    time, day = int(array['time'][index]), int(array['day'][index])
    date, signal_date = pd.Timestamp(day), pd.Timestamp(item['day']).normalize()
    return (index == int(item['signal_bar'])+1 and time >= pd.Timestamp(item['signal_time']).value
        and date == signal_date and date >= pd.Timestamp('2015-01-01') and date.weekday() < 5
        and time < day+18*3600000000000 and day != blocked_day
        and not array['ban'][index] and date not in bans)


def fill(state, array, index, target, reason, signal):
    old, current = state['x'], state['current']
    stamp = pd.Timestamp(int(array['time'][index]))
    state['ledger'].append(dict(bar=index, timestamp=stamp, old_x=old, x=target,
        delta_x=target-old, fee=.0005*abs(target-old), reason=reason, signal_bar=signal,
        campaign=current['campaign'], model_id=current['model_id'], fit_cutoff=current['fit_cutoff']))
    state['x'] = target
    if target == 0.:
        current.update(exit_bar=index, exit=stamp, exit_reason=reason, status='closed')
        state.update(current=None, blocked_day=int(array['day'][index]))


def opening(state, array, index, bans):
    current, pending = state['current'], state['pending']
    if current is not None and array['time'][index] >= current['cap'].value:
        fill(state, array, index, 0., 'cap', -1)
    elif pending is not None:
        target, signal, reason, item = pending
        if index != signal+1 or array['time'][index] < array['time'][signal]+TEN:
            raise ValueError('C109 pending instruction missed its next observed own open')
        if target == 0. and state['x'] > 0:
            fill(state, array, index, 0., reason, signal)
        elif target == 1. and state['x'] == 0:
            if fresh_entry(array, index, item, state['blocked_day'], bans):
                current = dict(item, campaign=len(state['campaigns'])+1, entry_bar=index,
                    entry=pd.Timestamp(int(array['time'][index])), status='open',
                    exit=pd.NaT, exit_bar=None, exit_reason=None,
                    cap=deadline(int(array['time'][index]), item['deadline_days']))
                state['current'] = current
                state['campaigns'].append(current)
                fill(state, array, index, 1., 'entry', signal)
            else:
                state['decisions'].append(dict(bar=index, phase='open', action='entry_rejected', signal_bar=signal,
                    clock=pd.Timestamp(int(array['time'][index])), model_id=item['model_id'], fit_cutoff=item['fit_cutoff']))
    state['pending'] = None


def journal_scores(state, bundle, row, scores, clock):
    bins = bins_for(row)[0]
    for head, value in scores.items():
        state['predictions'].append(dict(year=clock.year, fit_cutoff=bundle['fit_cutoff'],
            fit_id=bundle['fit_id'], model_id=bundle['model_id'], group=bundle['group'],
            head=head, role='current_entry', clock=clock, ticker=row['ticker'],
            score_ticks=str(value), **{f'b{i}': int(bins[i]) for i in range(8)}))


def opportunity(state, array, index, row, schedule, name, ablation):
    clock = pd.Timestamp(row['signal_time'])
    parameter = parameter_for(name, row.get('parameter'))
    reason, bundle, scores = 'undefined_features', None, {}
    if row['ready']:
        bundle = asof_bundle(schedule, row['ticker'], clock, group_for=group_for)
        if bundle is not None and bundle['valid']:
            parameter = parameter_for(name, bundle['parameter'])
            if (('parameter' in row and row['parameter'] != parameter)
                    or bundle['ablation'] != ablation):
                raise ValueError('Opportunity and fit parameter/snapshot mismatch')
            scores = predicted(bundle, row)
            journal_scores(state, bundle, row, scores, clock)
            reason = 'accepted' if accepted(name, scores, parameter, ablation) else 'forecast_gate'
        else:
            reason = 'no_fit' if bundle is None else bundle['reason']
    if reason == 'accepted':
        reason = ('guard' if not row['eligible'] else 'occupied' if state['x'] > 0 else
                  'blocked' if state['blocked_day'] == int(array['day'][index]) else
                  'warmup' if clock.year < 2015 else 'entry_intent')
    state['decisions'].append(dict(bar=index, phase='close', clock=clock, action=reason,
        model_id=None if bundle is None else bundle['model_id'],
        fit_cutoff=pd.NaT if bundle is None else bundle['fit_cutoff'],
        score_ticks=None if not scores else str(scores['return'])))
    if reason == 'entry_intent':
        item = dict(row, model_year=clock.year, fit_cutoff=bundle['fit_cutoff'],
            fit_id=bundle['fit_id'], group=bundle['group'],
            model_id=bundle['model_id'], model_sha256=bundle['model_id'],
            scores={key: str(value) for key, value in scores.items()})
        state['pending'] = (1., index, 'entry', item)


def single_ticker(array, records, schedule, name, bans, ablation):
    length = len(array['time'])
    state = dict(x=0., current=None, pending=None, blocked_day=None,
                 ledger=[], campaigns=[], predictions=[], decisions=[])
    positions = np.zeros(length)
    campaign_ids, pending_codes = np.zeros(length, np.int32), np.zeros(length, np.int8)
    lookup = {}
    for row in records:
        if pd.notna(row['signal_bar']):
            index = int(row['signal_bar'])
            if index in lookup:
                raise ValueError('Duplicate own fixed-clock opportunity')
            if not 0 <= index < length or array['time'][index]+TEN != pd.Timestamp(row['signal_time']).value:
                raise ValueError('Opportunity does not describe its observed closed signal bar')
            lookup[index] = row
    for index in range(length):
        opening(state, array, index, bans)
        positions[index] = state['x']
        current = state['current']
        campaign_ids[index] = 0 if current is None else current['campaign']
        if current is not None and array['volume'][index] > 0:
            price = array['close'][index]
            reason = 'lower' if price <= current['lower'] else 'target' if price >= current['target'] else None
            if reason is not None:
                state['pending'] = (0., index, reason, None)
        if index in lookup:
            opportunity(state, array, index, lookup[index], schedule, name, ablation)
        pending_codes[index] = 0 if state['pending'] is None else 1 if state['pending'][0] == 1 else -1
    states = pd.DataFrame(dict(bar=np.arange(length), vremya=pd.to_datetime(array['time']),
        closedtimestamp=pd.to_datetime(array['time']+TEN), position=positions,
        campaign=campaign_ids, pending=pending_codes))
    return dict(position=positions, states=states, ledger=pd.DataFrame(state['ledger']),
        campaigns=pd.DataFrame(state['campaigns']), decisions=pd.DataFrame(state['decisions']),
        model_predictions=pd.DataFrame(state['predictions']), ranks=pd.DataFrame())


def execute(frames, opportunities, schedule, name, div_bans=None, *, ablation=False):
    parameter_for(name)
    data = arrays(frames)
    result = {}
    for ticker, array in data.items():
        records = opportunities.loc[opportunities.ticker == ticker].to_dict('records')
        bans = {pd.Timestamp(x).normalize() for x in (div_bans or {}).get(ticker, [])}
        result[ticker] = single_ticker(array, records, schedule, name, bans, ablation)
    return result

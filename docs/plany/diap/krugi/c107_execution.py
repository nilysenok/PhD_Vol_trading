"""Array-based C107 causal execution. No fitting, loaders or pandas bar rows."""
import heapq
import hashlib
import json
import numpy as np
import pandas as pd
from c107_models import predict_integer
from c107_spec import CENTRES, ENTRY_MARGIN, parameter_for

TEN = 600000000000


def arrays(frames):
    result = {}
    for ticker, raw in sorted(frames.items()):
        time = raw.vremya.to_numpy(dtype='datetime64[ns]').view('i8')
        if len(time) > 1 and (np.diff(time) < TEN).any():
            raise ValueError('Overlapping/unsorted M10 execution bars')
        result[ticker] = dict(time=time, day=time//86400000000000*86400000000000,
            close=raw.close.to_numpy(float), volume=raw.volume.to_numpy(float),
            ban=raw.zapret_div.to_numpy(bool) if 'zapret_div' in raw else np.zeros(len(time), bool))
    return result


def clock(time, ticker):
    for i, value in enumerate(time):
        yield (int(value), 2, ticker, i)
        yield (int(value)+TEN, 0, ticker, i)


def deadline(time, days):
    date = pd.Timestamp(time).normalize()
    soft = date+pd.offsets.BDay(int(days))+pd.Timedelta(hours=18)
    hard = date+pd.offsets.BDay(6)+pd.Timedelta(hours=10)
    return min(soft, hard)


def state_for(length):
    return dict(x=0., current=None, pending=None, closed_day=None, ledger=[], campaigns=[],
        decisions=[], predictions=[], ranks=[], position=np.zeros(length),
        campaign_ids=np.zeros(length, np.int32), pending_codes=np.zeros(length, np.int8), seen=set())


def fill(state, array, i, target, reason, signal):
    current = state['current']
    stamp = pd.Timestamp(int(array['time'][i]))
    state['ledger'].append(dict(bar=int(i), timestamp=stamp, old_x=state['x'], x=float(target),
        delta_x=float(target-state['x']), fee=.0005*abs(target-state['x']), reason=reason,
        signal_bar=int(signal), campaign=current['campaign'], cap=current['cap']))
    state['x'] = float(target)
    if target == 0:
        current.update(exit_bar=int(i), exit=stamp, exit_reason=reason, status='closed')
        state.update(current=None, closed_day=int(array['day'][i]))


def allowed(array, i, item, bans):
    time, day = int(array['time'][i]), int(array['day'][i])
    signal = int(item['signal_bar'])
    signal_time = pd.Timestamp(item['signal_time']).value
    date = pd.Timestamp(day)
    return (time >= signal_time and i == signal+1 and day >= pd.Timestamp('2015-01-01').value
        and date.weekday() < 5 and day == pd.Timestamp(item['day']).normalize().value
        and time < day+18*3600000000000 and not array['ban'][i] and date not in bans)


def open_bar(state, array, i, bans, hashes):
    current, pending = state['current'], state['pending']
    if current is not None and array['time'][i] >= current['cap'].value:
        fill(state, array, i, 0., 'cap', -1)
    elif pending is not None:
        target, signal, reason, item = pending
        if i != signal+1 or array['time'][i] < array['time'][signal]+TEN:
            raise ValueError('Pending instruction not executed at next available own open')
        if target == 0 and state['x'] > 0:
            fill(state, array, i, 0., reason, signal)
        elif target == 1 and state['x'] == 0 and state['closed_day'] != int(array['day'][i]):
            if allowed(array, i, item, bans):
                current = dict(item, campaign=len(state['campaigns'])+1,
                    entry_bar=int(i), entry=pd.Timestamp(int(array['time'][i])),
                    cap=deadline(int(array['time'][i]), item['deadline_days']), status='open',
                    model_sha256=hashes[int(item['model_year'])])
                state['current'] = current
                state['campaigns'].append(current)
                fill(state, array, i, 1., 'entry', signal)
            else:
                state['decisions'].append(dict(bar=int(i), action='entry_rejected', signal_bar=signal))
    state['pending'] = None
    state['position'][i] = state['x']
    state['campaign_ids'][i] = 0 if state['current'] is None else state['current']['campaign']


def close_bar(state, array, i):
    current = state['current']
    if current is not None and array['volume'][i] > 0:
        price = array['close'][i]
        reason = 'lower' if price <= current['lower'] else 'target' if price >= current['target'] else None
        if reason is not None:
            state['pending'] = (0., int(i), reason, None)
    pending = state['pending']
    state['pending_codes'][i] = 0 if pending is None else 1 if pending[0] == 1 else -1


def scores_for(records, fit):
    ready = [row for row in records if row['ready']]
    if not fit.get('valid', False) or not ready:
        return {}
    bins = np.asarray([[row[f'b{i}'] for i in range(8)] for row in ready], dtype=np.int64)
    predicted = predict_integer(fit['model'], bins)
    return {row['ticker']: value for row, value in zip(ready, predicted)}


def score_journal(states, records, scores, year, name, role):
    ordered = sorted(scores, key=lambda ticker: (-scores[ticker], ticker))
    ranks = {ticker: j+1 for j, ticker in enumerate(ordered)}
    lookup = {row['ticker']: row for row in records}
    for ticker, value in scores.items():
        row = lookup[ticker]
        entry = dict(year=int(year), fit_id=f'{name}:{year}', score_ticks=str(value),
            role=role, clock=pd.Timestamp(row['signal_time']), ticker=ticker,
            **{f'b{i}': int(row[f'b{i}']) for i in range(8)})
        states[ticker]['predictions'].append(entry)
        states[ticker]['ranks'].append(dict(entry, rank=ranks[ticker], eligible=bool(row['eligible']),
                                           joint_ready=bool(row.get('joint_ready', False))))
    return ranks


def active_ranks(states, records, fits, name, cache, ablation=False):
    joint = len(records) == 17 and all(row['ready'] and row.get('joint_ready', False) for row in records)
    if not joint:
        return
    years = sorted({int(s['current']['model_year']) for s in states.values() if s['current'] is not None})
    lookup = {row['ticker']: row for row in records}
    for year in years:
        if year not in cache:
            cache[year] = scores_for(records, fits.get(year, {}))
        scores = cache[year]
        ranks = score_journal(states, records, scores, year, name, 'active_snapshot')
        for ticker, state in states.items():
            current = state['current']
            if current is None or int(current['model_year']) != year or ticker not in scores:
                continue
            if scores[ticker] <= 0 or ranks[ticker] > (17 if ablation else 8):
                if state['pending'] is None:
                    signal = int(lookup[ticker]['signal_bar'])
                    state['pending'] = (0., signal, 'rank_exit', None)


def policy_clock(states, data, records, fits, name, ablation=False):
    date = pd.Timestamp(records[0]['day']).normalize()
    year = date.year
    parameter = parameter_for(name, records[0].get('parameter', CENTRES[name]))
    scores = scores_for(records, fits.get(year, {}))
    for row in records:
        if int(row.get('model_year', year)) != year:
            raise ValueError('New opportunity must use current-year frozen model')
        value = row.get('score_ticks')
        if row['ticker'] in scores and value is not None and pd.notna(value) and int(value) != scores[row['ticker']]:
            raise ValueError('Opportunity score differs from immutable year model')
    ranks = score_journal(states, records, scores, year, name, 'current_entry')
    selected = {row['ticker'] for row in records if row['ready'] and row['eligible']
        and row['ticker'] in scores and (scores[row['ticker']] >= int(round(parameter*1e8))
             if name.endswith('-2') else scores[row['ticker']] > ENTRY_MARGIN)}
    if name.endswith('-3'):
        active_ranks(states, records, fits, name, {year: scores}, ablation)
        joint = len(records) == 17 and all(row['ready'] and row.get('joint_ready', False) for row in records)
        selected = set(sorted(selected, key=lambda ticker: (-scores[ticker], ticker))[:17 if ablation else int(parameter)]) if joint else set()
    for row in records:
        ticker, signal = row['ticker'], row['signal_bar']
        state = states[ticker]
        if signal is None or pd.isna(signal):
            continue
        signal = int(signal)
        if date.value in state['seen']:
            raise ValueError('More than one C107 opportunity per ticker/date')
        state['seen'].add(date.value)
        state['decisions'].append(dict(bar=signal, action='clock', signal_bar=signal,
            eligible=bool(row['eligible']), selected=ticker in selected, occupied=state['x'] > 0,
            score_ticks=None if ticker not in scores else str(scores[ticker]), rank=ranks.get(ticker)))
        if (ticker in selected and state['x'] == 0 and state['closed_day'] != date.value
                and date >= pd.Timestamp('2015-01-01')):
            state['pending'] = (1., signal, 'entry', dict(row))
        pending = state['pending']
        state['pending_codes'][signal] = 0 if pending is None else 1 if pending[0] == 1 else -1


def execute(frames, opportunities, models_byyear, name, div_bans=None, *, context=None, ablation=False):
    parameter_for(name)
    data = arrays(frames) if context is None else context
    states = {ticker: state_for(len(array['time'])) for ticker, array in data.items()}
    groups = {pd.Timestamp(key).value: part.to_dict('records')
              for key, part in opportunities.groupby('signal_time', sort=True)}
    for value, records in groups.items():
        if len({x['ticker'] for x in records}) != len(records) or pd.Timestamp(value).hour != 12 or pd.Timestamp(value).minute != 0:
            raise ValueError('Invalid or duplicate noon opportunity group')
    hooks = ((time, 1, '', -1) for time in sorted(groups))
    streams = [clock(array['time'], ticker) for ticker, array in data.items()]+[hooks]
    hashes = {int(year): hashlib.sha256(json.dumps(fit['model'], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
              for year, fit in models_byyear.items() if fit.get('valid', False)}
    bans = {ticker: {pd.Timestamp(x).normalize() for x in (div_bans or {}).get(ticker, set())} for ticker in data}
    for time, phase, ticker, i in heapq.merge(*streams):
        if phase == 0:
            close_bar(states[ticker], data[ticker], i)
        elif phase == 1:
            policy_clock(states, data, groups[time], models_byyear, name, ablation)
        else:
            open_bar(states[ticker], data[ticker], i, bans[ticker], hashes)
    result = {}
    for ticker, state in states.items():
        array = data[ticker]
        state_frame = pd.DataFrame(dict(bar=np.arange(len(array['time'])),
            timestamp=pd.to_datetime(array['time']+TEN), position=state['position'],
            campaign=state['campaign_ids'], pending_after_close=state['pending_codes']))
        result[ticker] = dict(position=state['position'], states=state_frame,
            **{key: pd.DataFrame(state[source]) for key, source in dict(ledger='ledger',
                campaigns='campaigns', decisions='decisions', model_predictions='predictions', ranks='ranks').items()})
    return result

"""Array-based C108 causal execution. No fitting, loaders or pandas bar rows."""
import heapq
import hashlib
import json
import numpy as np
import pandas as pd
from c108_models import predict_integer, bin_features
from c108_context import snapshot
from c108_continuation import node_features
from c108_spec import CENTRES, ENTRY_MARGIN, parameter_for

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


def predicted(fit, features, kind='BASE'):
    if not fit.get('valid', False):
        return None
    return predict_integer(fit['model'], bin_features([features], kind))[0]


def entry_score(row, heads, name, rates, parameter, ablation=False):
    if not row['ready'] or not all(fit.get('valid', False) for fit in heads.values()) or not heads:
        return dict(selected=False, reason='undefined_or_nofit')
    features = [float(row[f'x{i}']) for i in range(8)]
    if name.endswith('-1'):
        if ablation:
            value = predicted(heads['exc'], features)
            return dict(selected=value > parameter, score_ticks=str(value), head='exc')
        a = float(np.float64(row['A'])/np.float64(row['C']))
        fee = float(np.float64(.001)/np.float64(a))
        if a <= 0 or not np.isfinite([a, fee]).all():
            raise ValueError('Invalid scoring RETURN unit')
        value = predicted(heads['scaled'], features+[a, fee], 'M1')
        p, q = a.as_integer_ratio()
        return dict(selected=value*p > int(parameter)*q, score_ticks=str(value),
                    a=a, numerator=str(p), denominator=str(q), head='scaled')
    if name.endswith('-2'):
        n = predicted(heads['nominal'], features)
        d = predicted(heads['duration'], features)
        previous = pd.Timestamp(row['signal_time']).normalize()-pd.Timedelta(days=1)
        rate = rates.get(previous, np.nan)
        if not np.isfinite(rate):
            return dict(selected=False, reason='known_rate_missing')
        rb = 0 if ablation else int(round(float(np.float64(10000.)*np.float64(rate))))
        lhs = 36500*n-rb*max(0, d)
        return dict(selected=lhs > 36500*int(parameter), nominal_ticks=str(n),
                    duration_ticks=str(d), r_known=float(rate), r_bps=rb, score_lhs=str(lhs))
    value = predicted(heads['fresh'], features)
    return dict(selected=value > ENTRY_MARGIN, score_ticks=str(value), head='fresh')


def fresh_clock(states, records, fits, name, rates, parameter, ablation):
    for row in records:
        ticker, signal = row['ticker'], row['signal_bar']
        state = states[ticker]
        date = pd.Timestamp(row['day']).normalize()
        if signal is None or pd.isna(signal):
            continue
        if date.value in state['seen']:
            raise ValueError('Duplicate C108 noon event')
        state['seen'].add(date.value)
        year = pd.Timestamp(row['signal_time']).year
        score = entry_score(row, fits.get(year, {}), name, rates, parameter, ablation)
        journal = dict(score, ticker=ticker, clock=row['signal_time'], year=year, role='fresh')
        state['predictions'].append(journal)
        selected = bool(score['selected'] and row['eligible'])
        state['decisions'].append(dict(journal, bar=int(signal), action='fresh',
            eligible=bool(row['eligible']), occupied=state['x'] > 0, selected=selected))
        if (selected and state['x'] == 0 and state['closed_day'] != date.value
                and date >= pd.Timestamp('2015-01-01')):
            state['pending'] = (1., int(signal), 'entry', dict(row, model_year=year))
        pending = state['pending']
        state['pending_codes'][int(signal)] = 0 if pending is None else 1 if pending[0] else -1


def continuation_clock(states, data, fits, context, clock_time, threshold, ablation):
    if ablation:
        return
    stamp = pd.Timestamp(clock_time)
    candidates = [ticker for ticker, state in states.items() if state['current'] is not None
                  and state['pending'] is None and stamp < state['current']['cap']]
    if not candidates:
        return
    rows = snapshot(context, stamp)
    for ticker in candidates:
        state, row = states[ticker], rows[ticker]
        current = state['current']
        first = pd.Timestamp(current['entry']).normalize() == stamp.normalize()
        if stamp.hour not in (range(13, 18) if first else range(12, 18)) or stamp <= current['entry']:
            continue
        values = node_features(row, current, stamp)
        if values is None:
            continue
        fit = fits.get(int(current['model_year']), {}).get('continuation', {})
        value = predicted(fit, values, 'CONT')
        if value is None:
            continue
        signal = int(row['signal_bar'])
        journal = dict(ticker=ticker, clock=stamp, role='continuation',
            year=current['model_year'], score_ticks=str(value), threshold=int(threshold),
            campaign=current['campaign'], features=values)
        state['predictions'].append(journal)
        state['decisions'].append(dict(journal, bar=signal, action='keep' if value > threshold else 'exit'))
        if value <= threshold:
            state['pending'] = (0., signal, 'continuation', None)
            state['pending_codes'][signal] = -1


def execute(frames, opportunities, models_byyear, name, feature_context=None,
            parameter=None, ablation=False, annual_rates=None, div_bans=None):
    parameter = parameter_for(name, parameter)
    data = arrays(frames)
    states = {ticker: state_for(len(array['time'])) for ticker, array in data.items()}
    groups = {pd.Timestamp(key).value: part.to_dict('records')
              for key, part in opportunities.groupby('signal_time', sort=True)}
    hook_times = set(groups)
    if name.endswith('-3'):
        if feature_context is None:
            raise ValueError('Continuation needs full causal market feature context')
        for day in feature_context['calendar']:
            hook_times.update((day+pd.Timedelta(hours=h)).value for h in range(12, 18))
    hooks = ((time, 1, '', -1) for time in sorted(hook_times))
    streams = [clock(array['time'], ticker) for ticker, array in data.items()]+[hooks]
    hashes = {int(year): hashlib.sha256(json.dumps({h: f['model'] for h, f in heads.items()},
        sort_keys=True, separators=(',', ':')).encode()).hexdigest() for year, heads in models_byyear.items()}
    bans = {ticker: {pd.Timestamp(x).normalize() for x in (div_bans or {}).get(ticker, set())} for ticker in data}
    rates = pd.Series(dtype=float) if annual_rates is None else annual_rates
    for time, phase, ticker, i in heapq.merge(*streams):
        if phase == 0:
            close_bar(states[ticker], data[ticker], i)
        elif phase == 2:
            open_bar(states[ticker], data[ticker], i, bans[ticker], hashes)
        else:
            if name.endswith('-3'):
                continuation_clock(states, data, models_byyear, feature_context, time, parameter, ablation)
            if time in groups:
                fresh_clock(states, groups[time], models_byyear, name, rates, parameter, ablation)
    return execution_result(states, data)


def execution_result(states, data):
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




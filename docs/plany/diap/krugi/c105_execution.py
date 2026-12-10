"""Pure joint-clock long-only next-own-open execution, no financial engine."""
import copy
import heapq
import numpy as np
import pandas as pd
from c104_patterns import six_weekday_cap
from c105_context import prepare_basket
from c105_models import price_bin
from c105_peers import statistic


def initial_state(length):
    return dict(x=0., current=None, pending=None, closed_day=None, ledger=[],
                campaigns=[], decisions=[], stops=[], exit_peers=[], position=np.zeros(length))


def change(state, row, i, x, reason, signal):
    current = state['current']
    state['ledger'].append(dict(bar=int(i), timestamp=row.vremya, old_x=state['x'],
        x=float(x), delta_x=float(x-state['x']), fee=.0005*abs(x-state['x']),
        reason=reason, signal_bar=int(signal), campaign=current['campaign'], cap=current['cap']))
    state['x'] = float(x)
    if x == 0:
        current.update(exit_bar=int(i), exit=row.vremya, exit_reason=reason)
        state.update(current=None, closed_day=row.den)


def allowed(row, previous, item):
    return (item['eligible'] and row.den >= pd.Timestamp('2015-01-01')
        and row.den.weekday() < 5 and row.den == previous.den
        and 660 <= previous.minute <= 1070 and previous.vplus > 0
        and not bool(row.get('zapret_div', False))
        and (item['cap_kind'] == 'six' or row.vremya < item['cap']))


def process_open(state, context, i):
    b = context['bars']
    row, current, pending = b.iloc[i], state['current'], state['pending']
    if current is not None and row.vremya >= current['cap']:
        change(state, row, i, 0., 'cap', -1)
    elif pending is not None:
        target, signal, reason, item = pending
        if row.vremya < b.decision_time.iloc[signal] or i != signal+1:
            raise ValueError('Fill must be next own open after signal is closed')
        if target == 0 and state['x'] > 0:
            change(state, row, i, 0., reason, signal)
        elif target == 1 and state['x'] == 0 and state['closed_day'] != row.den:
            if allowed(row, b.iloc[signal], item):
                current = copy.deepcopy(item)
                current.update(campaign=len(state['campaigns'])+1, entry_bar=int(i),
                    entry=row.vremya, k=0, cap=six_weekday_cap(row.vremya)
                    if item['cap_kind'] == 'six' else item['cap'])
                state['current'] = current
                state['campaigns'].append(current)
                change(state, row, i, 1., 'entry', signal)
            else:
                state['decisions'].append(dict(bar=int(i), action='entry_rejected', signal_bar=signal))
    state['pending'] = None
    state['position'][i] = state['x']


def exit_reason(state, contexts, ticker, i, generated):
    current = state['current']
    context = contexts[ticker]
    row, prefix = context['bars'].iloc[i], context['prefix'].iloc[i]
    if row.vplus <= 0:
        return None
    name = current['name']
    if row.close <= current['lower']:
        return 'lower'
    if name == 'S5-1':
        m = active_peer_value(state, contexts, current, row, i)
        z = (row.close-current['base']['P'])/current['base']['A']
        return 'relative_convergence' if z-m >= 0 else None
    if name == 'S5-2':
        pi = generated['states'].iloc[i]['pi']
        return 'posterior_or_target' if pi <= .5 or row.close >= current['target'] else None
    if name == 'S5-3':
        current['k'] += 1
        k = current['k']
        if k >= 12:
            return 'node12'
        cell = price_bin(row.close, current['R1'], current['A'])
        fit = current['fit']
        state['stops'].append(dict(bar=int(i), k=k, b=cell, Q=fit['Q'][k, cell],
                                  n=int(fit['n'][k, cell]), fit_time=fit['fit_time']))
        return 'information_stop' if fit['n'][k, cell] < 5 or fit['Q'][k, cell] <= 0 else None
    if name == 'S6-1':
        j = generated['states'].iloc[i].J
        return 'hour_value_lost' if np.isfinite(j) and j <= 0 else None
    if name == 'S6-2':
        t = current['Tarm'] if current['ablation'] else prefix['T']
        return 'time_value_resolved' if prefix.W-t <= 0 or row.close >= t else None
    di = (prefix.W-current['base']['W0'])/current['base']['A']
    if current['ablation']:
        return 'own_value_lost' if di <= 0 else None
    m = active_peer_value(state, contexts, current, row, i, debt=True)
    gi = (row.close-current['base']['W0'])/current['base']['A']
    return 'peer_debt_resolved' if gi >= m or m <= 0 else None


def active_peer_value(state, contexts, current, row, i, debt=False):
    value, evidence = statistic(contexts, current['group'], row.decision_time, debt)
    state['exit_peers'].extend(dict(bar=int(i), campaign=current['campaign'],
                                   statistic=value, **record) for record in evidence)
    return value


def process_close(state, contexts, ticker, i, generated, lookup):
    row = contexts[ticker]['bars'].iloc[i]
    if state['current'] is not None:
        reason = exit_reason(state, contexts, ticker, i, generated)
        if reason is not None:
            state['pending'] = (0., int(i), reason, None)
    item = lookup.get(int(i))
    if item is not None:
        state['decisions'].append(dict(bar=int(i), action='event_observed',
            signal_bar=int(i), occupied=state['x'] > 0, eligible=item['eligible']))
        if state['x'] == 0 and state['closed_day'] != row.den and row.den >= pd.Timestamp('2015-01-01'):
            state['pending'] = (1., int(i), 'entry', item)


def event_clock(bars, ticker):
    for i, time in enumerate(bars.vremya):
        yield (time, 1, ticker, i)
        yield (time+pd.Timedelta(minutes=10), 0, ticker, i)


def simulate_basket(raws, generated, name=None, contexts=None):
    contexts = prepare_basket(raws) if contexts is None else contexts
    if set(raws) != set(generated) or set(raws) != set(contexts):
        raise ValueError('Execution basket/context/event inventories differ')
    states, lookups, streams = {}, {}, []
    for ticker, context in sorted(contexts.items()):
        b = context['bars']
        if len(b) > 1 and (b.vremya.iloc[1:].to_numpy() < b.decision_time.iloc[:-1].to_numpy()).any():
            raise ValueError('Overlapping raw bars')
        states[ticker] = initial_state(len(b))
        items = generated[ticker]['events'].to_dict('records')
        if len({x['signal_bar'] for x in items}) != len(items):
            raise ValueError('Duplicate C105 signal bar')
        lookups[ticker] = {int(x['signal_bar']): x for x in items}
        streams.append(event_clock(b, ticker))
    for _, phase, ticker, i in heapq.merge(*streams):
        if phase == 0:
            process_close(states[ticker], contexts, ticker, i, generated[ticker], lookups[ticker])
        else:
            process_open(states[ticker], contexts[ticker], i)
    result = {}
    for ticker, state in states.items():
        b = contexts[ticker]['bars']
        result[ticker] = dict(position=state['position'], positions=pd.DataFrame(dict(
            bar=np.arange(len(b)), timestamp=b.vremya, den=b.den, position=state['position'])),
            **{k: pd.DataFrame(state[k]) for k in ('ledger', 'campaigns', 'decisions', 'stops', 'exit_peers')})
    return result

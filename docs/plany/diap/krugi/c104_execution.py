"""Pure C104 next-existing-open fills. No history loader or financial rewrite."""
import numpy as np
import pandas as pd
from c103_inputs import normalize
from c104_patterns import confirmed_extrema, six_weekday_cap
from c104_spec import CENTRES, MODES


def entry_allowed(b, item, i):
    signal = int(item['signal_bar'])
    if not item.get('eligible', True) or i != signal+1 or i >= len(b):
        return False
    row, previous = b.iloc[i], b.iloc[signal]
    if row.vremya < previous.decision_time:
        raise ValueError('Next entry open precedes closed-bar signal availability')
    if row.den < pd.Timestamp('2015-01-01') or row.den.weekday() >= 5:
        return False
    if row.den != previous.den or not 660 <= previous.minute <= 1070 or previous.vplus <= 0:
        return False
    if bool(row.get('zapret_div', False)):
        return False
    return item['mode'] == 'swing' or row.vremya < item['cap']


def canonical_event(item, b, name):
    item = dict(item)
    rule = item.get('name', name)
    item.setdefault('mode', MODES.get(rule, 'barrier'))
    if item['mode'] not in {'barrier', 'pnf', 'swing', 'vwap', 'divergence'}:
        raise ValueError('Unknown C104 execution mode')
    item.setdefault('parameter', CENTRES.get(rule, 2))
    item.setdefault('eligible', True)
    item.setdefault('target', np.inf)
    item.setdefault('lower', -np.inf)
    item.setdefault('reason', 'handcrafted')
    signal = int(item['signal_bar'])
    item.setdefault('signal_time', b.decision_time.iloc[signal])
    if item['mode'] != 'swing' and pd.isna(item.get('cap', pd.NaT)):
        item['cap'] = b.den.iloc[signal]+pd.Timedelta(hours=18)
    return item


def record_change(ledger, b, i, old, target, campaign, reason, signal, cap):
    ledger.append(dict(bar=int(i), timestamp=b.vremya.iloc[i], signal_bar=int(signal),
        old_x=float(old), x=float(target), delta_x=float(target-old),
        fee=.0005*abs(target-old), campaign=campaign, reason=reason, cap=cap))


def close_campaign(state, b, i, reason, signal):
    current = state['current']
    record_change(state['ledger'], b, i, 1., 0., current['campaign'],
                  reason, signal, current['cap'])
    current.update(exit_bar=int(i), exit=b.vremya.iloc[i], exit_reason=reason)
    state.update(x=0., closed_day=b.den.iloc[i], pending=None, current=None)


def process_open(state, b, i):
    row, current, pending = b.iloc[i], state['current'], state['pending']
    if current is not None and row.vremya >= current['cap']:
        close_campaign(state, b, i, 'timer', -1)
    elif pending is not None:
        target, signal, reason, item = pending
        if row.vremya < b.decision_time.iloc[signal]:
            raise ValueError('Next pending fill precedes closed-bar decision')
        if target == 0 and state['x'] > 0:
            close_campaign(state, b, i, reason, signal)
        elif state['x'] == 0 and state['closed_day'] != row.den:
            if entry_allowed(b, item, i):
                cap = six_weekday_cap(row.vremya) if item['mode'] == 'swing' else item['cap']
                current = dict(item, entry_bar=int(i), entry=row.vremya, cap=cap,
                    campaign=len(state['campaigns'])+1, Z=item['lower'])
                state.update(x=1., current=current)
                state['campaigns'].append(current)
                record_change(state['ledger'], b, i, 0., 1., current['campaign'],
                              'entry', signal, cap)
            else:
                state['decisions'].append(dict(bar=int(i), signal_bar=signal,
                    action='entry_rejected', reason='clock_warmup_div_or_guard'))
    state['pending'] = None


def swing_exit(state, row, i, lows):
    current, old = state['current'], state['current']['Z']
    hit = row.close <= old
    selected = [x for x in lows if int(x['center_bar']) >= current['entry_bar']]
    if not hit and selected:
        current['Z'] = max(old, max(x['value'] for x in selected))
    state['stops'].append(dict(bar=int(i), campaign=current['campaign'],
        old_Z=old, next_Z=current['Z'], hit=hit,
        available_centers=[int(x['center_bar']) for x in lows],
        accepted_centers=[int(x['center_bar']) for x in selected]))
    return 'swing_stop' if hit else None


def exit_reason(state, row, i, w, lows, reversals):
    current = state['current']
    if row.vplus <= 0:
        return None
    mode = current['mode']
    if mode == 'swing':
        return swing_exit(state, row, i, lows)
    if row.close <= current['lower']:
        return 'lower'
    if mode == 'barrier' and row.close >= current['target']:
        return 'target'
    if mode == 'pnf' and i in reversals:
        return 'pnf_reversal'
    if mode in ('vwap', 'divergence') and row.close < w:
        return 'VWAP_exit'
    return None


def execution_aux(b, generated, events):
    table = generated.get('extrema') if isinstance(generated, dict) else None
    swing = events[events['mode'] == 'swing'] if not events.empty else events
    if table is None and not swing.empty:
        radii = set(int(x) for x in swing.parameter)
        if len(radii) != 1:
            raise ValueError('One frozen swing radius per simulation required')
        table = confirmed_extrema(b, radii.pop())
    lows = {}
    if table is not None and not table.empty:
        for item in table[table.kind == 'low'].to_dict('records'):
            lows.setdefault(int(item['confirmation_bar']), []).append(item)
    pnf = generated.get('pnf', pd.DataFrame()) if isinstance(generated, dict) else pd.DataFrame()
    reversals = set() if pnf.empty else set(pnf.loc[pnf.reversal_down.astype(bool), 'bar'].astype(int))
    total = b.vplus.groupby(b.den).cumsum()
    w = ((b.typical*b.vplus).groupby(b.den).cumsum()/total.where(total > 0)).to_numpy()
    return lows, reversals, w


def simulate(raw, generated, name=None):
    b = normalize(raw)
    table = generated['events'] if isinstance(generated, dict) else generated
    items = [canonical_event(x, b, name) for x in table.to_dict('records')]
    events = pd.DataFrame(items)
    if len({x['signal_bar'] for x in items}) != len(items):
        raise ValueError('Duplicate event on a signal bar')
    lookup = {int(x['signal_bar']): x for x in items}
    lows, reversals, w = execution_aux(b, generated, events)
    state = dict(x=0., current=None, pending=None, closed_day=None,
                 ledger=[], campaigns=[], stops=[], decisions=[], event_days=set())
    position = np.zeros(len(b))
    for i, row in b.iterrows():
        process_open(state, b, i)
        position[i] = state['x']
        if state['current'] is not None:
            reason = exit_reason(state, row, i, w[i], lows.get(int(i), []), reversals)
            if reason is not None:
                state['pending'] = (0., int(i), reason, None)
        item = lookup.get(int(i))
        if item is not None and row.vplus > 0 and row.den not in state['event_days']:
            state['event_days'].add(row.den)
            state['decisions'].append(dict(bar=int(i), signal_bar=int(i),
                action='event_observed', occupied=state['x'] > 0,
                eligible=item['eligible'], reason=item['reason']))
            if (state['x'] == 0 and state['closed_day'] != row.den and
                    row.den >= pd.Timestamp('2015-01-01')):
                state['pending'] = (1., int(i), 'entry', item)
    positions = pd.DataFrame(dict(bar=np.arange(len(b)), timestamp=b.vremya,
                                 den=b.den, position=position))
    return dict(position=position, positions=positions,
        ledger=pd.DataFrame(state['ledger']), campaigns=pd.DataFrame(state['campaigns']),
        stops=pd.DataFrame(state['stops']), decisions=pd.DataFrame(state['decisions']))

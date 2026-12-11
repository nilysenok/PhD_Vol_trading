"""Independent pure unit executions of one immutable C106 event stream."""
import math
import numpy as np
import pandas as pd
from c103_inputs import normalize

CAMPAIGN_COLUMNS = ('campaign_id', 'execution_id', 'ticker', 'signal_time',
                    'entry_time', 'entry_price', 'exit_time', 'exit_price', 'fees')


def canonical_event(item, bars, ticker):
    row = dict(item)
    bar = int(row.get('bar', row.get('signal_bar')))
    row.update(bar=bar, signal_bar=bar)
    row.setdefault('signal_time', bars.decision_time.iloc[bar])
    row.setdefault('signal_start', bars.vremya.iloc[bar])
    row.setdefault('signal_date', bars.den.iloc[bar])
    row.setdefault('positive_signal', bool(bars.vplus.iloc[bar] > 0))
    row.setdefault('source_id', 'handcrafted|'+ticker+'|'+pd.Timestamp(row['signal_time']).isoformat())
    row.setdefault('campaign_id', row['source_id'])
    row.setdefault('ticker', ticker)
    row.setdefault('price_guard', bool(row.get('eligible', True)))
    row.setdefault('stop', row.get('lower', -np.inf))
    row.setdefault('target', np.inf)
    row.setdefault('cap', bars.den.iloc[bar]+pd.Timedelta(hours=18))
    return row


def signal_eligible(item, bars, start_year):
    row = bars.iloc[item['bar']]
    return bool(item['price_guard'] and row.vplus > 0 and row.den.year >= start_year
                and row.den.weekday() < 5 and 660 <= row.minute <= 1070)


def fill_entry_allowed(item, bars, bar, start_year):
    source = int(item['bar'])
    row = bars.iloc[bar]
    if row.vremya < bars.decision_time.iloc[source]:
        raise ValueError('Entry precedes closed-bar availability')
    return bool(bar == source+1 and signal_eligible(item, bars, start_year)
        and row.den == bars.den.iloc[source] and row.vremya < item['cap']
        and not bool(row.get('zapret_div', False)))


def execute_change(state, bars, bar, target, reason, item, prefix):
    row, old = bars.iloc[bar], state['x']
    price = float(row.open)
    if not math.isfinite(price) or price <= 0:
        raise ValueError('Invalid actual fill price')
    fee = .0005*abs(target-old)
    if target == 1:
        identifier = item['source_id']
        current = dict(item, campaign_id=identifier, execution_id=prefix+'|'+identifier,
            entry_time=row.vremya, entry_price=price, entry_bar=int(bar),
            exit_time=pd.NaT, exit_price=np.nan, fees=fee)
        state['campaigns'].append(current)
        state['current'] = current
    current = state['current']
    ledger = dict(bar=int(bar), timestamp=row.vremya, old_x=old, x=target,
        delta_x=target-old, fee=fee, price=price, reason=reason,
        campaign_id=current['campaign_id'], execution_id=current['execution_id'])
    state['ledger'].append(ledger)
    if target == 0:
        current.update(exit_time=row.vremya, exit_price=price, exit_bar=int(bar),
                       exit_reason=reason, fees=float(current['fees']+fee))
        state.update(current=None, closed_day=row.den)
    state['x'] = float(target)
    return current


def process_open(state, bars, bar, start_year, prefix, row=None):
    row, old = bars.iloc[bar] if row is None else row, state['x']
    current, pending = state['current'], state['pending']
    kind, executed, item, reason = 'HOLD', False, current, 'hold'
    if current is not None and row.vremya >= current['cap']:
        item = execute_change(state, bars, bar, 0., 'cap', current, prefix)
        kind, executed, reason = 'EXIT', True, 'cap'
    elif pending is not None:
        kind, source, reason, item = pending
        if row.vremya < bars.decision_time.iloc[source]:
            raise ValueError('Pending fill precedes closed decision')
        if kind == 'EXIT' and old > 0:
            item = execute_change(state, bars, bar, 0., reason, current, prefix)
            executed = True
        elif kind == 'ENTRY' and old == 0 and state['closed_day'] != row.den:
            if fill_entry_allowed(item, bars, bar, start_year):
                item = execute_change(state, bars, bar, 1., 'entry', item, prefix)
                executed = True
            else:
                reason = 'entry_rejected'
    state['pending'] = None
    return dict(bar=int(bar), timestamp=row.vremya, kind=kind, executed=executed,
        position=state['x'], old_position=old, reason=reason,
        campaign_id=None if item is None else item['campaign_id'],
        source_id=None if item is None else item['source_id'],
        entry_time=None if item is None else item.get('entry_time'),
        signal_time=None if item is None else item['signal_time'],
        signal_start=None if item is None else item['signal_start'],
        signal_date=None if item is None else item['signal_date'],
        cap=None if item is None else item['cap'],
        positive_signal=False if item is None else item['positive_signal'],
        entry_eligible=False if item is None else signal_eligible(item, bars, start_year))


def process_close(state, bars, bar, item, start_year, row=None):
    row, current = bars.iloc[bar] if row is None else row, state['current']
    if current is not None and row.vplus > 0:
        reason = 'stop' if row.close <= current['stop'] else 'target' if row.close >= current['target'] else None
        if reason is not None:
            state['pending'] = ('EXIT', int(bar), reason, current)
    if item is None or row.vplus <= 0 or row.den in state['event_days']:
        return
    state['event_days'].add(row.den)
    eligible = signal_eligible(item, bars, start_year)
    requested = state['x'] == 0 and state['closed_day'] != row.den and row.den.year >= start_year
    state['decisions'].append(dict(bar=int(bar), timestamp=row.decision_time,
        source_id=item['source_id'], campaign_id=item['campaign_id'],
        signal_date=item['signal_date'], signal_start=item['signal_start'],
        potential=True, entry_eligible=eligible, entry_requested=bool(requested),
        occupied=state['x'] > 0))
    if requested:
        state['pending'] = ('ENTRY', int(bar), 'entry', item)


def simulate(raw, generated, start_year=2015):
    if start_year not in (2014, 2015):
        raise ValueError('Independent fresh2015 or shadow2014 execution required')
    bars = normalize(raw)
    table = generated['events'] if isinstance(generated, dict) else generated
    ticker = str(generated.get('ticker', 'T')) if isinstance(generated, dict) else 'T'
    events = [canonical_event(row, bars, ticker) for row in table.to_dict('records')]
    lookup = {int(row['bar']): row for row in events}
    if len(lookup) != len(events):
        raise ValueError('Duplicate source event on a bar')
    prefix = 'standalone2015' if start_year == 2015 else 'shadow2014'
    state = dict(x=0., current=None, pending=None, closed_day=None,
                 event_days=set(), campaigns=[], ledger=[], decisions=[])
    position, directives = np.zeros(len(bars)), []
    for bar, row in enumerate(bars.itertuples(index=False)):
        directives.append(process_open(state, bars, bar, start_year, prefix, row))
        position[bar] = state['x']
        process_close(state, bars, bar, lookup.get(bar), start_year, row)
    campaigns = pd.DataFrame(state['campaigns']) if state['campaigns'] else pd.DataFrame(columns=CAMPAIGN_COLUMNS)
    positions = pd.DataFrame(dict(bar=np.arange(len(bars)), timestamp=bars.vremya,
                                  den=bars.den, ticker=ticker, position=position))
    return dict(position=position, positions=positions, campaigns=campaigns,
        ledger=pd.DataFrame(state['ledger']), decisions=pd.DataFrame(state['decisions']),
        directives=pd.DataFrame(directives), events=table.copy(deep=True), execution_state=prefix)

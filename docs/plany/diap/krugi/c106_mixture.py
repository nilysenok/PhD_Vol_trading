"""Pure per-paper coordinator over already computed independent shadow states."""
import copy
import numpy as np
import pandas as pd
from c103_inputs import normalize
from c106_mix_state import initial_state, admit_intents, open_transition


def decision_map(expert, number):
    result = {}
    for row in expert['decisions'].to_dict('records'):
        item = dict(row, expert=number)
        result.setdefault(int(row['bar']), []).append(item)
    return result


def directive_rows(expert, number):
    rows = expert['directives'].to_dict('records')
    return {int(row['bar']): dict(row, expert=number) for row in rows}


def alpha_lookup(table):
    lookup = {}
    for row in table.to_dict('records'):
        day = pd.Timestamp(row['day']).normalize()
        if day in lookup or pd.Timestamp(row['cutoff']) != day:
            raise ValueError('Duplicate alpha day or non-calendar cutoff')
        lookup[day] = {0: float(row['a0']), 1: float(row['a1']), 2: float(row['a2'])}
    return lookup


def mixture_open(work, bars, bar, directives, alpha, row=None):
    row, old = bars.iloc[bar] if row is None else row, work['state']['x']
    batch = []
    for item in directives:
        directive = copy.deepcopy(item)
        key = (directive['expert'], directive.get('campaign_id'))
        directive['admission_intent'] = bool(work['pending'].get(key, False))
        batch.append(directive)
    due = work['cap'] is not None and row.vremya >= work['cap']
    result = open_transition(work['state'], batch, alpha, row.vremya,
        div_ban=bool(getattr(row, 'zapret_div', False)), cap_due=due)
    work.update(state=result['state'], pending={})
    target = result['target']
    if old == 0 and target > 0:
        campaign = dict(entry_bar=int(bar), entry_time=row.vremya,
            entry_price=float(row.open), exit_time=pd.NaT, fees=0.,
            campaign_id='mixture|'+work['ticker']+'|'+row.vremya.isoformat())
        work['campaigns'].append(campaign)
        work['current'] = campaign
        work['cap'] = row.den+pd.Timedelta(hours=18)
    fee = .0005*result['turnover']
    if result['turnover']:
        work['ledger'].append(dict(bar=int(bar), timestamp=row.vremya, old_x=old,
            x=target, delta_x=target-old, fee=fee, price=float(row.open),
            campaign_id=work['current']['campaign_id'], reason='cap' if due else 'netted_target'))
        work['current']['fees'] = float(work['current']['fees']+fee)
    if old > 0 and target == 0:
        work['current'].update(exit_time=row.vremya, exit_bar=int(bar), exit_price=float(row.open))
        work.update(current=None, cap=None)
    for item in result['journal']:
        if item['action'] != 'directive' or any(x.get('executed', False) for x in batch):
            work['participation'].append(dict(item, bar=int(bar)))
    if result['turnover'] or due or any(x.get('executed', False) for x in batch):
        work['netting'].append(dict(bar=int(bar), timestamp=row.vremya,
            old_x=old, x=target, actual_fee=fee,
            shadow_turnover=sum(abs(x['position']-x.get('old_position', x['position'])) for x in batch),
            participant1=work['state']['participants'][1], participant2=work['state']['participants'][2]))
    return target


def mixture_close(work, events, alpha, row):
    if not events:
        return
    batch = [dict(x, entry_eligible=bool(x['entry_eligible'])
                 and bool(x.get('entry_requested', False)) and row.den.year >= 2015)
             for x in events]
    result = admit_intents(work['state'], batch, alpha, row.decision_time)
    work['state'] = result['state']
    work['decisions'].extend(result['journal'])
    work['pending'] = {(x['expert'], x['campaign_id']): result['intents'][x['expert']]
                       for x in batch if result['intents'][x['expert']]}


def simulate(raw, expert1, expert2, alpha_table):
    bars = normalize(raw)
    first, second = decision_map(expert1, 1), decision_map(expert2, 2)
    d1, d2 = directive_rows(expert1, 1), directive_rows(expert2, 2)
    lookup = alpha_lookup(alpha_table)
    ticker = str(expert1['positions'].ticker.iloc[0]) if len(bars) else 'T'
    work = dict(state=initial_state(), pending={}, cap=None, current=None,
        ticker=ticker, campaigns=[], ledger=[], decisions=[], participation=[], netting=[])
    position = np.zeros(len(bars))
    masks = []
    for bar, row in enumerate(bars.itertuples(index=False)):
        if row.den not in lookup:
            raise ValueError('Missing precomputed global calendar alpha')
        alpha = lookup[row.den]
        batch = [d1[bar], d2[bar]] if bar > 0 else []
        position[bar] = mixture_open(work, bars, bar, batch, alpha, row)
        masks.append(dict(bar=int(bar), timestamp=row.vremya,
            participant1=work['state']['participants'][1], participant2=work['state']['participants'][2],
            blocked_day=work['state']['blocked_day'], a0=alpha[0], a1=alpha[1], a2=alpha[2]))
        mixture_close(work, first.get(int(bar), [])+second.get(int(bar), []), alpha, row)
    positions = pd.DataFrame(dict(bar=np.arange(len(bars)), timestamp=bars.vremya,
                                  den=bars.den, ticker=ticker, position=position))
    return dict(position=position, positions=positions, ledger=pd.DataFrame(work['ledger']),
        campaigns=pd.DataFrame(work['campaigns']), decisions=pd.DataFrame(work['decisions']),
        participation=pd.DataFrame(work['participation']), masks=pd.DataFrame(masks),
        netting=pd.DataFrame(work['netting']), alpha=alpha_table.copy(deep=True))

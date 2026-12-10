"""Pure joint-basket causal events. Closed-bar queries never see future peers."""
import numpy as np
import pandas as pd
from c105_context import prepare_basket
from c105_spec import parameter_for, CAP6
from c105_models import fit_bellman
from c105_paper import episodes, journal
from c105_peers import own_base, select, statistic
from c105_signals import daily_state, ordinary, hourly_values, fit_journal


def peer_step(contexts, ticker, i, name, a, state, ablation):
    context = contexts[ticker]
    row, level = context['bars'].iloc[i], context['levels'].iloc[i]
    debt = name == 'S6-3'
    time, positive = row.decision_time, row.vplus > 0
    evidence, payload, values = [], {}, {}
    if debt and time <= row.den+pd.Timedelta(hours=11):
        return False, False, payload, values, evidence
    if state['base'] is None and positive:
        base = own_base(context, i, debt, ablation)
        group, evidence = ({}, []) if debt and ablation else select(contexts, ticker, time, debt, ablation)
        if base is not None and group is not None:
            state.update(base=base, group=group, initialized=i)
    if state['base'] is None:
        return False, False, payload, values, evidence
    base = state['base']
    m, quotes = statistic(contexts, state['group'], time, debt)
    evidence.extend(quotes)
    later = state['initialized'] != i
    if not debt:
        z = (row.close-base['P'])/base['A']
        d = z-m
        event = later and positive and state['previous_D'] > -a >= d
        guard = level.S1 <= row.close < level.P
        state['previous_D'] = d
        values.update(D=float(d), M=float(m), z=float(z))
        payload.update(lower=float(level.S2))
    else:
        w = context['prefix'].W.iloc[i]
        di, gi = (w-base['W0'])/base['A'], (row.close-base['W0'])/base['A']
        increasing = di > state['previous_di']
        event = later and positive and increasing and (di >= a if ablation else m-di >= a and m > 0)
        guard = gi > di if ablation else di < gi < m
        state['previous_di'] = di
        values.update(B=float(m), di=float(di), gi=float(gi))
        payload.update(lower=float(row.close-base['A']))
    payload.update(group=state['group'], base=base)
    return event, guard, payload, values, evidence


def new_day(state, row, name, parameter, paper, ablation, fits, selections):
    state = daily_state()
    if name == 'S5-3':
        state['fit'] = fit_bellman(paper, row.den, int(parameter), ablation)
        records, chosen = fit_journal(state['fit'], row.den)
        fits.extend(records)
        selections.extend(chosen)
    return state


def generate_ticker(contexts, ticker, name, parameter, ablation):
    context = contexts[ticker]
    b = context['bars']
    paper = episodes(b, ticker, context) if name == 'S5-3' else []
    hour = hourly_values(context, ablation) if name == 'S6-1' else {}
    events, states, peers, fits, selections = [], [], [], [], []
    state, day = None, None
    for i, row in b.iterrows():
        if day != row.den:
            day = row.den
            state = new_day(state, row, name, parameter, paper, ablation, fits, selections)
        if name in ('S5-1', 'S6-3'):
            potential, guard, payload, values, evidence = peer_step(
                contexts, ticker, int(i), name, parameter, state, ablation)
            peers.extend(dict(decision_bar=int(i), **x) for x in evidence)
        else:
            potential, guard, payload, values = ordinary(context, int(i), name, parameter,
                state, hour, paper, ablation)
        level = context['levels'].iloc[i]
        potential = bool(potential and level.ready and row.den.weekday() < 5)
        states.append(dict(bar=int(i), timestamp=row.decision_time, potential=potential,
                           guard=bool(guard), ready=bool(level.ready), **values))
        if potential and not state['used']:
            state['used'] = True
            events.append(dict(signal_bar=int(i), signal_time=row.decision_time, name=name,
                parameter=parameter, eligible=bool(guard), reason='guard_ok' if guard else 'guard_failed',
                cap_kind='six' if name in CAP6 else 'daily',
                cap=row.den+pd.Timedelta(hours=18), ablation=bool(ablation), **payload))
    return dict(events=pd.DataFrame(events), states=pd.DataFrame(states), peers=pd.DataFrame(peers),
        fits=pd.DataFrame(fits), selected_labels=pd.DataFrame(selections), **journal(paper))


def generate_basket(raws, name, parameter=None, contexts=None, ablation=False):
    parameter = parameter_for(name, parameter)
    contexts = prepare_basket(raws) if contexts is None else contexts
    if set(raws) != set(contexts):
        raise ValueError('Context basket differs from supplied raw basket')
    return {ticker: generate_ticker(contexts, ticker, name, parameter, ablation)
            for ticker in sorted(raws)}

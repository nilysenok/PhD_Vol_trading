"""Own C105 per-paper execution; peer quotes are immutable causal queries.

No package fill or common-future availability: each paper owns exactly 1/17.
Since no other paper's trading state enters decisions, these streams commute.
"""
import copy
import numpy as np
import pandas as pd
from c105_independent_paper import cap_time
from c105_independent_models import price_bin
from c105_independent_peers import value,trace


def exit_at(contexts, ticker, i, active, generated, stops, peer_rows):
    ctx = contexts[ticker];row = ctx['bars'].iloc[i];p = ctx['prefix'].iloc[i]
    if row.vplus <= 0:
        return None
    if row.close <= active['lower']:
        return 'lower'
    name = active['name']
    if name == 'S5-1':
        m = value(contexts, active['group'], row.decision_time)
        peer_rows.extend(dict(bar=i,campaign=active['campaign'],statistic=m,**r) for r in trace(contexts,active['group'],row.decision_time))
        z = (row.close-active['base']['P'])/active['base']['A']
        return 'relative_convergence' if z >= m else None
    if name == 'S5-2':
        posterior = generated['states'].iloc[i]['pi']
        return 'posterior_or_target' if posterior <= .5 or row.close >= active['target'] else None
    if name == 'S5-3':
        active['k'] += 1
        if active['k'] == 12:
            return 'node12'
        k = active['k'];cell = price_bin(row.close, active['R1'], active['A']);fit = active['fit']
        stops.append(dict(bar=i,k=k,b=cell,Q=fit['Q'][k,cell],n=int(fit['n'][k,cell]),fit_time=fit['fit_time']))
        return 'information_stop' if fit['n'][k,cell] < 5 or fit['Q'][k,cell] <= 0 else None
    if name == 'S6-1':
        j = generated['states'].iloc[i].J
        return 'hour_value_lost' if np.isfinite(j) and j <= 0 else None
    if name == 'S6-2':
        t = active['Tarm'] if active['ablation'] else p['T']
        return 'time_value_resolved' if p.W <= t or row.close >= t else None
    d = (p.W-active['base']['W0'])/active['base']['A']
    if active['ablation']:
        return 'own_value_lost' if d <= 0 else None
    m = value(contexts, active['group'], row.decision_time, True)
    peer_rows.extend(dict(bar=i,campaign=active['campaign'],statistic=m,**r) for r in trace(contexts,active['group'],row.decision_time,True))
    g = (row.close-active['base']['W0'])/active['base']['A']
    return 'peer_debt_resolved' if g >= m or m <= 0 else None


def can_enter(b, i, signal, event):
    row, previous = b.iloc[i], b.iloc[signal]
    if i != signal+1 or row.vremya < previous.decision_time:
        raise ValueError('Noncausal own fill')
    return (event['eligible'] and row.den.year >= 2015 and row.den.weekday() < 5
            and row.den == previous.den and 660 <= previous.minute <= 1070
            and previous.vplus > 0 and not bool(row.get('zapret_div',False))
            and (event['cap_kind'] == 'six' or row.vremya < event['cap']))


def paper(contexts, ticker, generated):
    ctx = contexts[ticker];b = ctx['bars'];position = np.zeros(len(b))
    lookup = {int(e['signal_bar']):e for e in generated['events'].to_dict('records')}
    active, pending, closed, ledger, campaigns, x = None, None, None, [], [], 0.
    decisions,stops,peer_rows = [],[],[]
    for i, row in b.iterrows():
        transition = None
        if active is not None and row.vremya >= active['cap']:
            transition = (0.,'cap',-1)
        elif pending is not None:
            target, signal, reason, event = pending
            if target == 0 and active is not None:
                transition = (0.,reason,signal)
            elif target == 1 and active is None and closed != row.den and can_enter(b,i,signal,event):
                active = copy.deepcopy(event)
                active.update(campaign=len(campaigns)+1,entry_bar=i,entry=row.vremya,k=0,
                              cap=cap_time(row.vremya) if event['cap_kind']=='six' else event['cap'])
                campaigns.append(active)
                transition = (1.,'entry',signal)
            elif target == 1:
                decisions.append(dict(bar=i,action='entry_rejected',signal_bar=signal))
        pending = None
        if transition is not None:
            target, reason, signal = transition
            ledger.append(dict(bar=i,timestamp=row.vremya,old_x=x,x=target,delta_x=target-x,
                               fee=.0005*abs(target-x),reason=reason,signal_bar=signal,
                               campaign=active['campaign'],cap=active['cap']))
            x = target
            if x == 0:
                active.update(exit_bar=i,exit=row.vremya,exit_reason=reason)
                active, closed = None, row.den
        position[i] = x
        if active is not None:
            reason = exit_at(contexts,ticker,i,active,generated,stops,peer_rows)
            if reason is not None:
                pending = (0.,i,reason,None)
        event = lookup.get(i)
        if event is not None:
            decisions.append(dict(bar=i,action='event_observed',signal_bar=i,occupied=x>0,eligible=event['eligible']))
        if event is not None and active is None and closed != row.den and row.den.year >= 2015:
            pending = (1.,i,'entry',event)
    return dict(position=position,ledger=pd.DataFrame(ledger),campaigns=pd.DataFrame(campaigns),
                decisions=pd.DataFrame(decisions),stops=pd.DataFrame(stops),exit_peers=pd.DataFrame(peer_rows))


def simulate(contexts, generated):
    return {ticker:paper(contexts,ticker,generated[ticker]) for ticker in sorted(contexts)}

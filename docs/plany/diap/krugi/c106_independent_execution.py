"""Own C106 dual unit executions of immutable source events; pure."""
import copy
import numpy as np
import pandas as pd
from c104_independent_patterns import prepare


def canonical(item,bars,ticker):
    e = dict(item);i = int(e.get('bar',e.get('signal_bar')))
    e.update(bar=i,signal_bar=i)
    e.setdefault('source_id','handcrafted|'+ticker+'|'+bars.decision_time.iloc[i].isoformat())
    e.setdefault('campaign_id',e['source_id']);e.setdefault('signal_time',bars.decision_time.iloc[i])
    e.setdefault('signal_start',bars.vremya.iloc[i]);e.setdefault('signal_date',bars.den.iloc[i])
    e.setdefault('cap',bars.den.iloc[i]+pd.Timedelta(hours=18))
    e.setdefault('positive_signal',bars.vplus.iloc[i]>0)
    e.setdefault('price_guard',e.get('eligible',True));e.setdefault('stop',e.get('lower',-np.inf))
    e.setdefault('target',np.inf);e.setdefault('ticker',ticker)
    return e


def entry_eligible(e,bars,year):
    r = bars.iloc[e['bar']]
    return bool(e['price_guard'] and r.vplus>0 and r.den.year>=year
                and r.den.weekday()<5 and 660<=r.minute<=1070)


def change(state,bars,i,x,reason,e,prefix):
    row = bars.iloc[i];old = state['x'];price = float(row.open)
    if not np.isfinite(price) or price<=0:raise ValueError('Invalid open')
    fee = .0005*abs(x-old)
    if x:
        state['current'] = dict(e,execution_id=prefix+'|'+e['source_id'],entry_time=row.vremya,
            entry_price=price,entry_bar=i,exit_time=pd.NaT,exit_price=np.nan,fees=fee)
        state['campaigns'].append(state['current'])
    current = state['current']
    state['ledger'].append(dict(bar=i,timestamp=row.vremya,old_x=old,x=x,delta_x=x-old,
        fee=fee,price=price,reason=reason,campaign_id=current['campaign_id'],execution_id=current['execution_id']))
    if not x:
        current.update(exit_time=row.vremya,exit_bar=i,exit_price=price,exit_reason=reason,fees=current['fees']+fee)
        state.update(current=None,closed_day=row.den)
    state['x'] = x
    return current


def at_open(s,b,i,year,prefix):
    row = b.iloc[i];old = s['x'];e = s['current'];kind,done,reason = 'HOLD',False,'hold'
    if e is not None and row.vremya>=e['cap']:
        e = change(s,b,i,0.,'cap',e,prefix);kind,done,reason = 'EXIT',True,'cap'
    elif s['pending'] is not None:
        kind,signal,reason,e = s['pending']
        if row.vremya<b.decision_time.iloc[signal]:raise ValueError('Fill before close')
        if kind=='EXIT' and old:
            e = change(s,b,i,0.,reason,s['current'],prefix);done = True
        elif kind=='ENTRY' and not old and s['closed_day']!=row.den:
            valid = (i==signal+1 and entry_eligible(e,b,year) and row.den==b.den.iloc[signal]
                     and row.vremya<e['cap'] and not bool(row.get('zapret_div',False)))
            if valid:e=change(s,b,i,1.,'entry',e,prefix);done=True
            else:reason='entry_rejected'
    s['pending'] = None
    keys = ('campaign_id','source_id','entry_time','signal_time','signal_start','signal_date','cap')
    fields = {k:e.get(k) if e else None for k in keys}
    return dict(bar=i,timestamp=row.vremya,kind=kind,executed=done,position=s['x'],old_position=old,reason=reason,
        positive_signal=bool(e and e['positive_signal']),entry_eligible=bool(e and entry_eligible(e,b,year)),**fields)


def simulate(raw,generated,start_year=2015):
    if start_year not in (2014,2015):raise ValueError('Unknown execution state')
    b = prepare(raw)['bars'];ticker = generated.get('ticker','T')
    events = [canonical(e,b,ticker) for e in generated['events'].to_dict('records')]
    lookup = {e['bar']:e for e in events}
    if len(lookup)!=len(events):raise ValueError('Duplicate event bar')
    s = dict(x=0.,current=None,pending=None,closed_day=None,campaigns=[],ledger=[],decisions=[],days=set())
    prefix = 'standalone2015' if start_year==2015 else 'shadow2014'
    p = np.zeros(len(b));directives = []
    for i,r in b.iterrows():
        directives.append(at_open(s,b,i,start_year,prefix));p[i]=s['x']
        current = s['current']
        if current is not None and r.vplus>0:
            reason = 'stop' if r.close<=current['stop'] else 'target' if r.close>=current['target'] else None
            if reason:s['pending']=('EXIT',i,reason,current)
        e = lookup.get(i)
        if e is not None and r.vplus>0 and r.den not in s['days']:
            s['days'].add(r.den)
            s['decisions'].append(dict(bar=i,timestamp=r.decision_time,source_id=e['source_id'],campaign_id=e['campaign_id'],
                signal_date=e['signal_date'],signal_start=e['signal_start'],potential=True,
                entry_eligible=entry_eligible(e,b,start_year),occupied=s['x']>0,
                entry_requested=not s['x'] and s['closed_day']!=r.den and r.den.year>=start_year))
            if not s['x'] and s['closed_day']!=r.den and r.den.year>=start_year:
                s['pending']=('ENTRY',i,'entry',e)
    return dict(position=p,positions=pd.DataFrame(dict(bar=np.arange(len(b)),timestamp=b.vremya,den=b.den,ticker=ticker,position=p)),
        directives=pd.DataFrame(directives),ledger=pd.DataFrame(s['ledger']),campaigns=pd.DataFrame(s['campaigns']),
        decisions=pd.DataFrame(s['decisions']),events=generated['events'].copy(deep=True))

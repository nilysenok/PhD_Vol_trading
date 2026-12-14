"""Independent batched close/open actor for one fixed C128 policy."""
import math
import numpy as np
import pandas as pd
from c110_independent_clock import next_weekday
from c114_independent_pipeline import DECISIONS,LEDGER
from c116_independent_execution import ORDERS
from c128_independent_prior import AUDIT,encoded,conflicts


def tapes(cache):
    out={}
    for t,b in sorted(cache.raw.items()):
        if cache.error is not None:b=b.loc[b.vremya<cache.error[0]]
        out[t]=dict(times=pd.DatetimeIndex(b.vremya),open=b.open.to_numpy(float),div=b['div'].to_numpy(float) if 'div' in b else np.zeros(len(b)),
            ban=b.zapret_div.to_numpy(bool) if 'zapret_div' in b else np.zeros(len(b),bool),x=np.zeros(len(b)),cursor=0,active=None,pending=None,sold=None,memory=None)
    return out


def sell(t,z,i,time,ledger):
    a=z['active'];day=time.normalize();why='cap' if time>=a['cap'] else 'vwap'
    ledger.append(dict(ticker=t,bar=i,timestamp=time,old_x=1.,x=0.,delta_x=-1.,fee=.0005,price=float(z['open'][i]),source_id=a['source_id'],reason=why,cap=a['cap']))
    loss=(math.log(float(z['open'][i])/a['price'])+.87*math.fsum(z['div'][a['entry']+1:i+1]))-.001
    if loss<0:z['memory']=(i,a['price'])
    z['active']=None;z['sold']=day


def purchase(t,z,i,time,pending,ledger):
    e,order=pending;order.update(status='div' if z['ban'][i] else 'filled',open_bar=i)
    if z['ban'][i]:return
    day=time.normalize();cap=day+pd.Timedelta(hours=18) if e['reason']=='day' else next_weekday(day,minute=630 if e['strategy']=='S5' else 610)
    z['active']=dict(entry=i,price=float(z['open'][i]),source_id=e['source_id'],cap=cap,day=e['reason']=='day',target=None,start=time)
    ledger.append(dict(ticker=t,bar=i,timestamp=time,old_x=0.,x=1.,delta_x=1.,fee=.0005,price=float(z['open'][i]),source_id=e['source_id'],reason='entry',cap=cap))


def select(time,batch,state,name,history,first_ok,decisions,orders,audit):
    day=time.normalize();available={e['ticker']:e for e in batch if day.year>=2015 and state[e['ticker']]['active'] is None and state[e['ticker']]['sold']!=day and (e['reason']!='day' or first_ok.get((e['ticker'],day),False))}
    losers=set()
    if name in ('C128:S5-2','C128:REVERSE-S5','C128:NEUTRAL-S5'):
        mode='REVERSE' if ':REVERSE-' in name else 'NEUTRAL' if ':NEUTRAL-' in name else 'CENTRE'
        losers,rows=conflicts(available,day,history,mode);audit.extend(rows)
    for e in batch:
        t=e['ticker'];z=state[t];reason='warmup' if day.year<2015 else 'selected' if t in available else 'occupied_or_closed_day'
        if reason=='selected' and name in ('C128:S5-1','C128:LOSS-S5'):
            memory=z['memory'];audit.append(dict(ticker=t,bar=int(e['bar']),kind='memory',detail=encoded(dict(sale=-1 if memory is None else memory[0]))))
            z['memory']=None
            if memory is not None and (name=='C128:LOSS-S5' or float(z['close'][e['bar']])<memory[1]):reason='loss'
        if reason=='selected' and t in losers:reason='conflict'
        chosen=reason=='selected';decisions.append(dict(ticker=t,source_id=e['source_id'],bar=int(e['bar']),decision_time=time,action='source',selected=chosen,reason=reason))
        if chosen:
            order=dict(ticker=t,source_id=e['source_id'],bar=int(e['bar']),status='pending',open_bar=-1);orders.append(order);z['pending']=(e,order)


def execute(cache,generated,name,horizon,history):
    state=tapes(cache);decisions=[];orders=[];ledger=[];audit=[];events={};first={};first_ok={}
    for e in generated['events'].to_dict('records'):events.setdefault(pd.Timestamp(e['signal_time']),[]).append(e)
    for key,time in generated.get('_first',{}).items():first.setdefault(time,[]).append(key)
    for t,z in state.items():z['close']=cache.raw[t].close.to_numpy(float)
    pieces=[z['times'].asi8 for z in state.values()]+[np.array([s.value for s in events],dtype=np.int64),np.array([s.value for s in first],dtype=np.int64)]
    for z in cache.day.values():pieces.append((z['times']+pd.Timedelta(minutes=10)).asi8)
    clock=np.unique(np.concatenate(pieces))
    for stamp in clock:
        time=pd.Timestamp(stamp);day=time.normalize()
        for t,z in state.items():
            if z['pending'] is not None:
                e,o=z['pending'];end=pd.Timestamp(e['signal_date'])+pd.Timedelta(minutes=1070 if e['reason']=='day' else 1140)
                if time>=end:o['status']='expired';z['pending']=None
            a=z['active']
            if a is not None and a['day'] and a['target'] is None:
                s=time-pd.Timedelta(minutes=10);j=cache.day[t]['at'].get(s)
                if j is not None and s>=a['start']:
                    c=cache.day[t]['cols']
                    if c['close'][j]>=c['Wstd'][j]:a['target']=time
        for key in first.get(time,[]):
            t,d=key;first_ok[key]=bool(state[t]['active'] is None and state[t]['sold']!=d)
        select(time,events.get(time,[]),state,name,history,first_ok,decisions,orders,audit)
        for t,z in state.items():
            i=z['cursor']
            if i>=len(z['times']) or z['times'][i]!=time:continue
            a=z['active']
            if a is not None and (time>=a['cap'] or (a['target'] is not None and time>=a['target'])):sell(t,z,i,time,ledger)
            if z['pending'] is not None:
                e,o=z['pending'];start=e['signal_time'] if e['reason']=='day' else day+pd.Timedelta(minutes=1100)
                end=pd.Timestamp(e['signal_date'])+pd.Timedelta(minutes=1070 if e['reason']=='day' else 1140)
                if day==e['signal_date'] and start<=time<end:purchase(t,z,i,time,z['pending'],ledger);z['pending']=None
            z['x'][i]=float(z['active'] is not None);z['cursor']+=1
    for z in state.values():
        if z['pending'] is not None:
            e,o=z['pending'];end=pd.Timestamp(e['signal_date'])+pd.Timedelta(minutes=1070 if e['reason']=='day' else 1140)
            if horizon>=end:o['status']='expired'
    tables=dict(decisions=pd.DataFrame(decisions,columns=DECISIONS).astype({'selected':bool}),orders=pd.DataFrame(orders,columns=ORDERS),ledger=pd.DataFrame(ledger,columns=LEDGER))
    pieces=[f for f in (generated['audit'],pd.DataFrame(audit,columns=AUDIT)) if len(f)]
    tables['audit']=(pd.concat(pieces,ignore_index=True) if pieces else generated['audit'].copy()).astype({'bar':'int64'})
    return {t:z['x'] for t,z in state.items()},tables

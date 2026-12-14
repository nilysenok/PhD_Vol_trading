"""Own binary entry/expiry/cap and early exit transitions."""
import pandas as pd
from c110_independent_clock import next_weekday


def free(state,day):
    return state['active'] is None and state['pending'] is None and state['bought']!=day and state['sold']!=day


def decide(state,t,time,route,decisions,orders,W=None,replaced=False):
    selected=not replaced and free(state,time.normalize())
    decisions.append(dict(ticker=t,decision_time=time,route=route,selected=bool(selected),reason='replaced' if replaced else 'selected' if selected else 'blocked'))
    if selected:
        order=dict(ticker=t,decision_time=time,route=route,status='pending',bar=-1);orders.append(order)
        state['pending']=dict(order=order,start=time if route=='EARLY' else time.normalize()+pd.Timedelta(minutes=1100),
            end=time.normalize()+pd.Timedelta(minutes=840 if route=='EARLY' else 1140),W=W)


def expire(state,time):
    p=state['pending']
    if p is not None and time>=p['end']:p['order']['status']='expired';state['pending']=None


def ledger_row(rows,t,a,i,time,x,price,reason):
    rows.append(dict(ticker=t,decision_time=a['decision_time'],route=a['route'],bar=int(i),timestamp=time,x=float(x),fee=.0005,price=float(price),reason=reason))


def opened(state,t,raw,i,time,strategy,ledger):
    a=state['active'];day=time.normalize()
    if a is not None:
        due=time>=a['cap'];early=a.get('exit') is not None and a['exit']<=time<day+pd.Timedelta(minutes=1140) and day==a['F'].normalize()
        if due or early:
            reason=('time' if a['route']=='EARLY' else 'cap') if due else ('target' if a['route']=='EARLY' else 'early_exit')
            ledger_row(ledger,t,a,i,time,0,raw.open.iat[i],reason);state['active']=None;state['sold']=day
    p=state['pending']
    if p is None or not p['start']<=time<p['end']:return None
    order=p['order'];order['bar']=int(i);order['status']='div' if bool(raw.zapret_div.iat[i]) else 'filled';state['pending']=None
    if order['status']=='div':return None
    cap=day+pd.Timedelta(minutes=1020) if order['route']=='EARLY' else min(next_weekday(day,minute=630 if strategy=='S5' else 610),next_weekday(day,6,600))
    a=dict(order,F=time,price=float(raw.open.iat[i]),cap=cap,W=p['W'],exit=None)
    ledger_row(ledger,t,a,i,time,1,a['price'],'entry');state['active']=a;state['bought']=day
    return a

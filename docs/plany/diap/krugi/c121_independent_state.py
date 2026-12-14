"""Own C121 state transitions; no financial engine or author state imported."""
import numpy as np
import pandas as pd
from c110_independent_clock import next_weekday

DECISIONS='ticker source_id bar decision_time reason selected'.split()
LEDGER='ticker source_id bar timestamp old_x x fee price reason'.split()
ACTIONS='ticker source_id timestamp action'.split()
MODES='timestamp mode active below above'.split()


def action(rows,ticker,active,time,kind):
    rows.append(dict(ticker=ticker,source_id=active['event']['source_id'],timestamp=time,action=kind))


def decide(state,event,ticker,time,kind,mode,decisions):
    why='warmup' if time.year<2015 else event['reason'] if event['reason']!='ready' else 'occupied' if state['x']>0 or state['blocked']==time.normalize() else 'selected'
    decisions.append(dict(ticker=ticker,source_id=event['source_id'],bar=int(event['bar']),decision_time=time,reason=why,selected=why=='selected'))
    if why=='selected':
        quantity=.5 if kind=='A' or (kind=='C' and mode=='RED') else 1.
        state['pending']=dict(event=event,quantity=quantity,expiry=time.normalize()+pd.Timedelta(hours=18))


def credit(state,data,i,position,time,ticker,offset,actions):
    a=state['active']
    if a is None:return
    x=float(position[i]);previous=float(position[i-1]) if i else 0.
    gap=previous*np.log(data['open'][i]/data['close'][i-1]) if previous else 0.
    dv=(previous*.87)*data['div'][i];body=x*np.log(data['close'][i]/data['open'][i])
    a['G']+=float((gap+dv)+body);a['K']+=.0005*abs(x-previous)
    if not a['add'] and time<a['T0'] and data['volume'][i]>0 and a['G']-a['K']>=(.00025,.0005,.00075)[offset+1] and data['close'][i]>=a['event']['L_star']:
        a['add']=True;state['target']=(1.,'add');action(actions,ticker,a,time,'add')


def vote(states,quotes,time,mode,offset,modes):
    active={t:s for t,s in states.items() if s['x']>0};m=len(active);below=above=0;new=mode
    if not m:new='NORMAL'
    elif m>=2 and all(t in quotes and quotes[t][0].normalize()==time.normalize() and pd.Timedelta(0)<=time-quotes[t][0]<=pd.Timedelta(minutes=20) for t in active):
        below=sum(quotes[t][1]<s['active']['event']['L_star'] for t,s in active.items())
        above=sum(quotes[t][1]>s['active']['event']['L_star'] for t,s in active.items())
        if mode=='NORMAL' and below*(3,2,3)[offset+1]>(1,1,2)[offset+1]*m:new='RED'
        elif mode=='RED' and above==m:new='NORMAL'
    if new!=mode:
        modes.append(dict(timestamp=time,mode=new,active=m,below=int(below),above=int(above)))
        q=.5 if new=='RED' else 1.
        for s in states.values():
            if s['active'] is not None and not s['exit']:s['target']=(q,'reduce' if q<s['x'] else 'restore')
            if s['pending'] is not None:s['pending']['quantity']=q
    return new


def timer(state,kind,event_id,time,ticker,policy,offset,previous,actions):
    a=state['active']
    if a is None or a['event']['source_id']!=event_id:return
    if kind=='T0' and policy in ('B','ROLL'):
        good=policy=='ROLL' or (previous is not None and previous['volume']>0 and previous['close']>a['event']['L_star'] and previous['close']>a['entry'])
        if good:
            action(actions,ticker,a,time,'renew')
            state['target']=((.25,.5,.75)[offset+1] if policy=='B' else .5,'renew');a['deadline']=a['T1'];return
    if kind=='T0' or a['deadline']==a['T1']:
        state['exit']=True;state['target']=None


def transition(state,ticker,bar,time,price,target,reason,ledger):
    old=state['x']
    if target!=old:
        ledger.append(dict(ticker=ticker,source_id=state['active']['event']['source_id'],bar=int(bar),timestamp=time,
            old_x=float(old),x=float(target),fee=.0005*abs(target-old),price=float(price),reason=reason))
        state['x']=float(target)


def opened(state,data,i,time,ticker,policy,ledger,actions):
    if state['active'] is not None and (state['exit'] or time>=state['active']['deadline']):
        transition(state,ticker,i,time,data['open'][i],0.,'exit',ledger)
        state.update(active=None,target=None,exit=False,blocked=time.normalize())
    if state['active'] is not None and state['target'] is not None:
        value,reason=state['target'];state['target']=None
        if value>state['x'] and data['ban'][i]:action(actions,ticker,state['active'],time,'div')
        else:transition(state,ticker,i,time,data['open'][i],value,reason,ledger)
    pending=state['pending']
    if pending is None:return None
    state['pending']=None
    if data['ban'][i]:action(actions,ticker,pending,time,'div');return None
    if not(time>=pending['event']['signal_time'] and time<pending['expiry'] and time.normalize()==pending['event']['signal_date']):raise ValueError('Invalid pending entry clock')
    t0=next_weekday(time,minute=630 if pending['event']['strategy']=='S5' else 610);t1=t0.normalize()+pd.Timedelta(hours=18)
    state['active']=dict(event=pending['event'],entry=float(data['open'][i]),T0=t0,T1=t1,deadline=t0,add=False,G=0.,K=0.)
    transition(state,ticker,i,time,data['open'][i],pending['quantity'],'entry',ledger)
    return t0,t1,pending['event']['source_id']

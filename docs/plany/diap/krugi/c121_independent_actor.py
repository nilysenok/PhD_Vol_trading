"""Own event-stream merger: publish closed bars, controllers/timers/source, then opens."""
import heapq
import numpy as np
import pandas as pd
from c121_independent_state import DECISIONS,LEDGER,ACTIONS,MODES,action,decide,credit,vote,timer,opened


def arrays(frame):
    return dict(time=pd.DatetimeIndex(frame.vremya),**{k:frame[k].to_numpy(float) for k in ('open','close','volume')},
        div=frame['div'].to_numpy(float) if 'div' in frame else np.zeros(len(frame)),
        ban=frame['zapret_div'].to_numpy(bool) if 'zapret_div' in frame else np.zeros(len(frame),bool))


def simulate(cache,events,policy,offset,horizon):
    data={t:arrays(b) for t,b in cache.raw.items()};positions={t:np.zeros(len(b)) for t,b in cache.raw.items()}
    states={t:dict(x=0.,active=None,pending=None,target=None,exit=False,blocked=None) for t in data}
    heap=[];serial=0;decisions=[];ledger=[];actions=[];modes=[];quotes={};mode='NORMAL'
    def push(time,kind,ticker,index=-1,payload=None):
        nonlocal serial
        if time<=horizon:
            serial+=1;heapq.heappush(heap,(time.value,serial,kind,ticker,index,payload))
    def stream(ticker,i,kind):
        d=data[ticker]
        if i>=len(d['time']):return
        time=d['time'][i]+(pd.Timedelta(minutes=10) if kind=='close' else pd.Timedelta(0))
        if cache.error is not None and (time>=cache.error[0] if kind=='open' or not cache.error[1] else time>cache.error[0]):return
        push(time,kind,ticker,i)
    for t in sorted(data):stream(t,0,'open');stream(t,0,'close')
    for e in events.to_dict('records'):push(pd.Timestamp(e['signal_time']),'source',e['ticker'],payload=e)
    while heap:
        time=pd.Timestamp(heap[0][0]);batch=[];closed={}
        if cache.error is not None and not cache.error[1] and time>=cache.error[0]:break
        while heap and heap[0][0]==time.value:batch.append(heapq.heappop(heap))
        closes=[r for r in batch if r[2]=='close'];opens=[r for r in batch if r[2]=='open']
        for _,_,_,t,i,_ in closes:
            d=data[t];closed[t]=dict(volume=float(d['volume'][i]),close=float(d['close'][i]))
            if d['volume'][i]>0:quotes[t]=(time,float(d['close'][i]))
            if policy=='A':credit(states[t],d,i,positions[t],time,t,offset,actions)
            stream(t,i+1,'close')
        for _,_,k,t,_,p in batch:
            if k=='expire' and states[t]['pending'] is not None and states[t]['pending']['event']['source_id']==p:
                action(actions,t,states[t]['pending'],time,'expired');states[t]['pending']=None
        if policy=='C' and closes and time.year>=2015:mode=vote(states,quotes,time,mode,offset,modes)
        for _,_,k,t,_,p in batch:
            if k in ('T0','T1'):timer(states[t],k,p,time,t,policy,offset,closed.get(t),actions)
        for _,_,k,t,_,e in batch:
            if k=='source':
                decide(states[t],e,t,time,policy,mode,decisions)
                if states[t]['pending'] is not None:push(states[t]['pending']['expiry'],'expire',t,payload=e['source_id'])
        for _,_,_,t,i,_ in opens:
            result=opened(states[t],data[t],i,time,t,policy,ledger,actions)
            if result is not None:
                t0,t1,sid=result;push(t0,'T0',t,payload=sid)
                if policy in ('B','ROLL'):push(t1,'T1',t,payload=sid)
            positions[t][i]=states[t]['x'];stream(t,i+1,'open')
    if cache.error is not None:
        positions={t:x[:int(data[t]['time'].searchsorted(cache.error[0]))] for t,x in positions.items()}
    tables={key:pd.DataFrame(rows,columns=columns) for key,rows,columns in (
        ('decisions',decisions,DECISIONS),('ledger',ledger,LEDGER),('actions',actions,ACTIONS),('modes',modes,MODES))}
    tables['decisions']['selected']=tables['decisions'].selected.astype(bool)
    return positions,tables

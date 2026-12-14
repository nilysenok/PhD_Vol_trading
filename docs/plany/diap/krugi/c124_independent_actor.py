"""Own global heap: closes, expiry/probes/decisions, then contemporaneous opens."""
import heapq
import numpy as np
import pandas as pd
from c124_independent_math import DECISIONS,ORDERS,LEDGER,PROBES,protection
from c124_independent_state import free,decide,expire,opened
from c124_independent_rotation import rotation


def night(cache,generated,states,time,policy,offset,decisions,orders,probes):
    events=generated['events'];ev=events.loc[events.signal_time==time]
    swap=rotation(cache,generated,states,time,policy,offset,free,probes) if policy in ('B','NEUTRAL') else None
    for e in ev.sort_values('ticker').itertuples():
        decide(states[e.ticker],e.ticker,time,'NIGHT',decisions,orders,replaced=swap is not None and e.ticker==swap[0])
    if swap is not None:decide(states[swap[1]],swap[1],time,'SWAP',decisions,orders)


def simulate(cache,generated,policy,offset,horizon,requests,probes):
    states={t:dict(active=None,pending=None,bought=None,sold=None) for t in cache.raw}
    positions={t:np.zeros(len(b)) for t,b in cache.raw.items()};heap=[];serial=0;decisions=[];orders=[];ledger=[]
    def push(time,kind,t='',i=0,payload=None):
        nonlocal serial
        if time<=horizon:serial+=1;heapq.heappush(heap,(time.value,serial,kind,t,i,payload))
    def stream(t,i,kind):
        b=cache.raw[t] if kind=='open' else cache.contexts[t]['bars']
        if i>=len(b):return
        at=b.vremya.iat[i]+pd.Timedelta(minutes=0 if kind=='open' else 10)
        if cache.error is not None and (at>=cache.error[0] if kind=='open' or not cache.error[1] else at>cache.error[0]):return
        push(at,kind,t,i)
    for t in sorted(states):stream(t,0,'open')
    for e in requests:push(e['time'],'early',e['ticker'],payload=e['W'])
    days=sorted({d for ctx in cache.contexts.values() for d in ctx['standard'].den if d.year>=2015})
    for d in days:
        if policy!='EARLY':push(d+pd.Timedelta(minutes=1070),'night')
        for minute in (840,1020,1140):push(d+pd.Timedelta(minutes=minute),'timer')
    while heap:
        time=pd.Timestamp(heap[0][0]);batch=[]
        if cache.error is not None and not cache.error[1] and time>=cache.error[0]:break
        while heap and heap[0][0]==time.value:batch.append(heapq.heappop(heap))
        for _,_,kind,t,i,_ in batch:
            if kind=='close':
                b=cache.contexts[t]['bars'];a=states[t]['active']
                if a is not None and a['route']=='EARLY' and time<a['cap']:
                    if a['F']<=b.vremya.iat[i] and b.volume.iat[i]>0 and b.close.iat[i]>=a['W']:a['exit']=time if a['exit'] is None else a['exit']
                    stream(t,i+1,'close')
        for state in states.values():expire(state,time)
        for _,_,kind,t,i,payload in batch:
            if kind=='protect' and states[t]['active'] is payload and protection(cache,t,payload,time,policy,probes):payload['exit']=time
            elif kind=='early':decide(states[t],t,time,'EARLY',decisions,orders,W=payload)
            elif kind=='night':night(cache,generated,states,time,policy,offset,decisions,orders,probes)
        for _,_,kind,t,i,_ in batch:
            if kind!='open':continue
            a=opened(states[t],t,cache.raw[t],i,time,cache.strategy,ledger)
            if a is not None and a['route']=='EARLY':stream(t,i,'close')
            if a is not None and policy in ('C','UNCOND'):
                push(max(a['F'],time.normalize()+pd.Timedelta(minutes=1120+10*offset)),'protect',t,payload=a)
            positions[t][i]=float(states[t]['active'] is not None);stream(t,i+1,'open')
    if cache.error is not None:positions={t:x[:int(pd.DatetimeIndex(cache.raw[t].vremya).searchsorted(cache.error[0]))] for t,x in positions.items()}
    tables={k:pd.DataFrame(v,columns=c) for k,v,c in [('decisions',decisions,DECISIONS),('orders',orders,ORDERS),('ledger',ledger,LEDGER),('probes',probes,PROBES)]}
    tables['decisions']['selected']=tables['decisions'].selected.astype(bool)
    return positions,tables

"""One closed prefix per session. Position state is deliberately absent."""
import json
import math
import numpy as np
import pandas as pd
from c114_votes import EVENTS,STEP
from c130_spec import strategy_for

AUDIT = ['ticker','bar','kind','detail']


def number(x):
    if x is None:
        return None
    if not math.isfinite(x):
        raise ValueError('Nonfinite observed volume or price')
    return float(x).hex()


def aggregates(p,v,mask):
    vol = v[mask]
    total = math.fsum(vol)
    return (len(vol),total,math.fsum(p[mask]*vol)/total if total else None)


class Sessions:
    def __init__(self,ctx,minute):
        n = ctx['standard']
        self.day = ctx['days']
        self.idx = pd.DatetimeIndex(n.vremya)
        self.dates = self.idx.normalize()
        self.start = np.flatnonzero(~self.dates.duplicated())
        close_time = self.dates+pd.Timedelta(minutes=minute)
        self.last = self.idx+STEP==close_time
        self.ready = n.source_ready.to_numpy(bool)
        self.raw = n.bar.to_numpy()
        self.o,self.h,self.l,self.c,self.v,self.w = (
            n[k].to_numpy(float) for k in ('open','high','low','close','volume','Wstd'))
        self.p = ((self.h+self.l)+self.c)/3.
        if not np.isfinite(self.p).all():
            raise ValueError('Bad typical price')

    def slices(self):
        for j in np.flatnonzero(self.last & self.ready & (self.v>0)):
            date = self.dates[j]
            if self.day.at[date,'A20']>0 and self.day.at[date,'Q0']>0:
                yield int(j),slice(int(self.start[self.start.searchsorted(j,'right')-1]),int(j)+1)

    def above(self,window,pivot):
        prices,v = self.p[window],self.v[window]
        _,u,z = aggregates(prices,v,prices>pivot)
        return u,z,math.fsum(v)

    def pivot(self,j,window,policy):
        i = window.start
        if not i:
            return None
        a = int(self.start[self.start.searchsorted(i)-1])
        prev = np.flatnonzero(self.last[a:i])
        if not len(prev) or self.v[a+prev[0]]<=0:
            return None
        close = self.c[i-1]
        level = ((self.h[a:i].max()+self.l[a:i].min())+close)/3.
        old = self.above(slice(a,a+int(prev[0])+1),level)
        new = self.above(window,level)
        yes = False
        if close<=level<self.c[j] and old[0]>0 and new[0]>0:
            size,price,total = (u>v for u,v in zip(new,old))
            yes = {'S5-1':price and size,'HOME-S5':True,'TOTAL-S5':price and total,
                   'PRICE-S5':price,'SIZE-S5':size}[policy]
        return level,dict(p=number(level),prev=number(close),c=number(self.c[j]),
                          old=list(map(number,old)),new=list(map(number,new)),yes=bool(yes))

    def flow(self,j,window):
        p,v = self.p[window],self.v[window]
        o,c = self.o[window],self.c[window]
        w = self.w[j]
        up = aggregates(p,v,(v>0)&(c>o))
        down = aggregates(p,v,(v>0)&(c<o))
        share = math.fsum(v[p>w])/math.fsum(v)
        return w,self.c[j],up,down,share


def signed(group):
    n,v,z = group
    return [n,number(v),number(z)]


def session(snapshot,ticker,policy,n):
    w,c,up,down,_ = snapshot[ticker]
    peers = [(t,row[4],bool(row[1]>row[0])) for t,row in sorted(snapshot.items()) if t!=ticker]
    yes = False
    if policy in ('S6-2','DISCOUNT-S6','MAJ-S6'):
        if c<w and 2*len(peers)>n-1 and peers:
            yes = {'S6-2':math.fsum(row[1] for row in peers)/len(peers)>.5,
                   'MAJ-S6':2*sum(row[2] for row in peers)>len(peers),'DISCOUNT-S6':True}[policy]
    elif c>w and up[0] and down[0]:
        yes = policy=='UP-S6' or (up[2]>down[2] and
            {'ORDER-S6':True,'BIG-S6':up[1]>down[1],'COUNT-S6':up[0]<down[0],
             'S6-1':up[1]<down[1]}[policy])
    return w,dict(w=number(w),c=number(c),up=signed(up),down=signed(down),
                  peers=[[t,number(f),vote] for t,f,vote in peers],yes=bool(yes))


def observe(contexts,name,offset,horizon,damage=None):
    strategy = strategy_for(name)
    pivot = strategy=='S5'
    minute = (1070 if pivot else 780)+10*offset
    policy,kind = name[5:],'pivot' if pivot else 'day'
    observations,events,queue,by_date = [],[],[],{}
    for t,ctx in sorted(contexts.items()):
        tape = Sessions(ctx,minute)
        for j,window in tape.slices():
            start = tape.idx[j]
            date = tape.dates[j]
            if start+STEP>horizon:
                continue
            if pivot:
                result = tape.pivot(j,window,policy)
                if result is None:
                    continue
            else:
                result = None
                by_date.setdefault(date,{})[t] = tape.flow(j,window)
            queue.append((t,int(tape.raw[j]),date,start,float(tape.day.at[date,'Q0']),result))
    for t,bar,date,start,q,result in queue:
        price,info = result if pivot else session(by_date[date],t,policy,len(contexts))
        observations.append((t,bar,kind,json.dumps(info,sort_keys=True,separators=(',',':'))))
        if info['yes']:
            at = start+STEP
            sid = f'C130|{t}|{at.isoformat()}|{name}|{offset}'
            events.append((t,sid,strategy,bar,start,at,date,True,q,price,kind))
    return observations,pd.DataFrame(events,columns=EVENTS)

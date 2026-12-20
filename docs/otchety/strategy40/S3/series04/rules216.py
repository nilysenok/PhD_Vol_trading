import numpy as np
from daily3 import take

LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if p.meeting:
        s.clear()
        return p.base
    if s.get('used'):
        return None
    queue=s.setdefault('times',{})
    k=d['hour_k'][:i].reshape(-1,len(old))
    c=d['hour_c'][:i].reshape(-1,len(old))
    up=k[-9:]&~k[-10:-1]
    valid=p.valid&p.passed&k[-1]&~p.base
    if h.sum()==3 and np.array_equal(h,p.base):
        for j in np.flatnonzero(valid&up.any(0)):
            if j not in queue:
                queue[j]=len(held)-9+np.flatnonzero(up[:,j])[0]
                trace[j]=1
        return None
    sale,who=np.nonzero((fills[-9:]<0)&p.base&~h)
    if not len(sale) or not queue:
        return None
    s['used']=True
    oldname=who[0]
    trace[oldname]=2
    eligible=[]
    for j,t in queue.items():
        if not valid[j]:
            continue
        if key=='D':
            when=np.flatnonzero(up[sale[0]:,j])
            if not len(when):
                continue
            t=when[0]
        elif key!='E':
            if not k[t:,j].all():
                continue
            if key=='B':
                early=c[:t,j]
                history=early[np.isfinite(early)]
                if not len(history) or np.round(np.nanmin(c[t:,j]),12)<=np.round(history[-1],12):
                    continue
        eligible.append((t,j))
    eligible.sort(reverse=key=='F')
    if eligible and key=='C':
        t,j=eligible[0]
        x=c[:,j]
        if np.round(x[np.isfinite(x)][-1],12)<np.round(x[t],12):
            trace[j]=4
            eligible.pop(0)
    if eligible:
        winner=eligible[0][1]
        trace[winner]=3
        team=p.base.copy()
        team[oldname]=False
        team[winner]=True
        return team

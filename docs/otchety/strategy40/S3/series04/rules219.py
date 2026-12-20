import numpy as np
from daily3 import take

LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if key=='D':
        return p.base if p.meeting else None
    marks=d['hour_c'][:i].reshape(-1,len(old)).round(12)
    def latest(j):
        v=marks[:,j]
        return v[np.isfinite(v)][-1] if np.isfinite(v).any() else np.nan
    if p.meeting:
        s.clear()
        remove=np.flatnonzero(old&h&~p.base)
        new=np.flatnonzero(p.base&~old&~h)
        team=p.base.copy()
        if len(new) and len(remove):
            j,q=remove[0],new[0]
            u=np.flatnonzero(fills[:,j]>0)[-1]
            s.update(pair=(i,j,q,u,latest(q)))
            trace[j],trace[q]=1,2
            team[q]=False
        return team
    if not s:
        return None
    day,j,q,u,cost=s['pair']
    sale=np.flatnonzero(fills[9*day:,j]<0)+9*day
    if not len(sale) and key!='E':
        return None
    winner=q
    if key in 'BCF':
        t=sale[0]
        k=d['hour_k'][:i].reshape(-1,len(old))
        activated=(k[t:]&~k[t-1:-1]).any(0)&k[-1]
        if key=='B':
            history=marks[u:t,q]
            high=(t//9==i-1 and k[-1,q] and np.isfinite(cost)
                  and np.isfinite(history).any() and latest(q)>np.nanmax(history))
            if not high and not activated[q]:
                trace[q]=4
                return None
        elif key=='F' or latest(q)<cost:
            pool=p.valid&p.passed&~h&~old&k[-1]
            if key=='C':
                pool &= ~p.base&activated
            order=p.first[pool[p.first]]
            if len(order):
                winner=order[0]
            elif key=='F':
                trace[q]=4
                s.clear()
                return None
    s.clear()
    trace[winner]=3 if winner==q else 5
    team=old.copy()
    team[winner]=True
    return team

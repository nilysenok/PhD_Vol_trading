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
        pair=p.prev&p.base
        if (p.prev.sum()==3 and p.base.sum()==3 and pair.sum()==2 and
                np.array_equal(old,p.prev) and np.array_equal(pair,h)):
            u=np.flatnonzero(p.prev&~pair)[0]
            v=np.flatnonzero(p.base&~pair)[0]
            trace[u],trace[v]=1,2
            if key!='D':
                s.update(first=i,holder=pair,u=u,v=v)
        if not s:
            return p.base
    if not s:
        return None
    v,u=s['v'],s['u']
    if i>s['first']:
        k=d['hour_k'][:i].reshape(-1,len(old))
        on=(k[-9:]&~k[-10:-1]).any(0)
        if key=='B':
            ready=np.isfinite(d['hour_c'][i-1,:,u]).all() and not k[-9:,u].any()
        elif key=='A':
            ready=on[v] and not (on&s['holder']).any()
        elif key=='C':
            gone=(fills[9*s['first']:]<0).any(0)
            ready=on[v] and (s['holder']&~gone).any()
        else:
            ready=on[v]
        if ready:
            trace[v]=3
            s.clear()
            return p.base
    if p.meeting:
        return p.prev if key in 'CF' else s['holder']

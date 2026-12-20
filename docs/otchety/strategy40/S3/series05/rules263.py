import numpy as np
from daily3 import take
from daily3 import frame

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if p.meeting:
        s.clear()
        ordered = p.first[(p.base&~old)[p.first]]
        if not len(ordered):
            return p.base
        j,wait = ordered[0],ordered[1:]
        trace[j] = 1
        lost = old&~p.base
        sold = lost&h
        q = frame(d,i-1)
        crossed = q.valid[j] and (lost&p.valid&q.valid&(p.x[j]>p.x)&(q.x[j]<=q.x)).any()
        if key=='D' or key=='A' and not crossed or key in 'BI' and not sold.any():
            trace[wait] = 4
            return p.base
        s.update(j=j,pool=wait,sold=sold)
        if key in 'CJ':
            t = i-1
            while key=='C' and t>0 and d['fresh'][t-1,j] and d['c'][t,j]>d['c'][t-1,j]:
                t -= 1
            s['price'] = np.where(d['fresh'][t],d['c'][t],np.inf)
        v = p.base.copy()
        v[wait] = False
        trace[wait] = 2
        return v
    if not len(s.get('pool',[])) or key=='E':
        return
    pool = s['pool']
    if key in 'AG' and not (fills[-9:,s['j']]>0).any():
        return
    if key in 'BI':
        gone = (fills[-9:]<0).any(0)&s['sold']
        if not gone.any():
            return
        s['sold'][gone] = False
        released = pool[:gone.sum()] if key=='B' else pool
    elif key in 'CJ':
        released = pool[(d['fresh'][i-1]&(d['c'][i-1]>=s['price']))[pool]]
    else:
        released = pool
    if len(released):
        s['pool'] = pool[~np.isin(pool,released)]
        trace[released] = 3
        v = old.copy()
        v[released] = True
        return v

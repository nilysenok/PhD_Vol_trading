import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    p.old=old
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from daily3 import frame


def entry(d,p,key,j,buy,held,fills):
    i=p.day-1
    t=buy//9
    pool=np.flatnonzero(p.old&p.base&~held[-1].astype(bool))
    if not len(pool):
        return None
    if key=='A':
        if len(pool)==2 and i>t and held[-1].sum()==1:
            q=frame(d,i)
            if (p.valid[j] and q.valid[j] and p.valid[pool].all() and q.valid[pool].all()
                    and (p.x[pool]>p.x[j]).all() and (q.x[pool]<q.x[j]).all()):
                return pool
        return None
    if not d['fresh'][i-1:i+1,j].all():
        return None
    if key=='B':
        if i<=t or not d['fresh'][t:i+1,j].all():
            return None
        a=d['c'][t:i+1,j].round(12)
        if a.max()>a[0] or a[-1]>=a[-2]:
            return None
        for z in pool:
            v=d['c'][t:i+1,z].round(12)
            if d['fresh'][t:i+1,z].all() and v[-1]>v[0]>=v[:-1].max():
                return a[0],z
    elif d['c'][i,j].round(12)<=d['c'][i-1,j].round(12):
        k=d['hour_k'][:p.day].reshape(-1,17)
        for z in pool:
            steps=np.flatnonzero(k[buy:,z]&~k[buy-1:-1,z])+buy
            if len(steps) and steps[0]>=9*i and k[steps[0]:,z].all():
                return z


def recover(d,p,key,j,sale,level):
    t=p.day-1
    if key=='A':
        return p.valid[j] and p.valid[level].all() and p.x[j]>p.x[level].max()
    if key=='B':
        return d['fresh'][t,j] and d['c'][t,j].round(12)>level[0]
    cols=[j,level]
    return (d['fresh'][t-1:t+1,cols].all() and
            (np.diff(d['c'][t-1:t+1,cols].round(12),axis=0)>0).all())

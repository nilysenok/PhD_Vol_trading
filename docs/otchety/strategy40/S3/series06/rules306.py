import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    p.raw=key
    policy='ABCABCDEF'['ABCDEFGIJ'.index(key)]
    return apply(d,p,policy,s,old,held,fills,trace,entry,recover)


def entry(d,p,key,j,buy,held,fills):
    i=p.day-1
    t,h=divmod(buy,9)
    price=d['hour_o'][t,h,j].round(12)
    last=d['c'][i,j].round(12)
    if not d['fresh'][i,j]:
        return
    if key=='A':
        path=d['c'][t:p.day,j][d['fresh'][t:p.day,j]].round(12)
        if last<path.max():
            return path.max(),min(price,path.min())
    elif key=='B':
        if last<price and p.passed[j]:
            return price
    else:
        rivals=np.flatnonzero(p.valid&p.base&(p.x>p.x[j]))
        if p.valid[j] and len(rivals)==2:
            return rivals,np.flatnonzero(p.valid&~p.base&(p.x<p.x[j]))


def recover(d,p,key,j,sale,level):
    if not d['fresh'][p.day-1,j]:
        return False
    a=slice(sale//9,p.day)
    duel=p.raw in 'ABC'
    if key=='C':
        rivals,outsiders=level
        if not (p.valid[j] and p.valid[rivals].all() and p.x[j]>=p.x[rivals].max()):
            return False
        x=d['hh'][a].round(12)
        seen=d['fresh'][a]&np.isfinite(x)&(x>0)
        passed=seen[:,outsiders]&seen[:,[j]]&(x[:,outsiders]>x[:,[j]])
        return not (duel and passed.any())
    ok=d['fresh'][a,j]
    path=d['c'][a,j].round(12)
    if key=='A':
        return path[-1]>=level[0] and (not duel or path[ok].min()>=level[1])
    return path[-1]>=level and (not duel or d['passed'][a,j][ok].all())

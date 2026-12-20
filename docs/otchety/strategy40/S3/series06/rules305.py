import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    p.raw=key
    policy='ABCABCGIJ'['ABCDEFGIJ'.index(key)]
    return apply(d,p,policy,s,old,held,fills,trace,entry,recover)


def entry(d,p,key,j,buy,held,fills):
    i=p.day-1
    group=np.flatnonzero(held[-1])
    failed=d['fresh'][i-1:i+1].all(0)&(d['c'][i].round(12)<d['c'][i-1].round(12))
    full=p.raw in 'DEF'
    if key=='B':
        if len(group)>=2 and failed[group].all() and p.valid[group].all():
            if full or j!=group[p.x[group].argmax()]:
                return group
        return
    q=group[failed[group]]
    if len(q)<2 or j not in q:
        return
    when=np.array([np.flatnonzero(fills[:,u]>0)[-1] for u in q])
    q=q[np.argsort(when,kind='stable')]
    if key=='A':
        if full or j==q[0]:
            return q[:1]
    else:
        z=np.sort(when)
        q=q[d['c'][i,q].round(12)<d['hour_o'][z//9,z%9,q].round(12)]
        if len(q)>1 and j in q and (full or j==q[-1]):
            return q[:list(q).index(j)+1]


def recover(d,p,key,j,sale,level):
    i=p.day-1
    if not d['fresh'][i-1:i+1,level].all():
        return False
    rise=d['c'][i,level].round(12)>d['c'][i-1,level].round(12)
    return rise[-1] and not rise[:-1].any() if key=='C' else rise.all()

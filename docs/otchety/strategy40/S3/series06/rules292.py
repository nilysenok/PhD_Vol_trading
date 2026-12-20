import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from daily3 import frame


def entry(d,p,key,j,buy,held,fills):
    if buy//9>=p.day-1:
        return None
    q=frame(d,p.day-1)
    valid=p.valid&q.valid
    free=~(p.base|p.prev)&valid
    if key=='B':
        group=p.base&held[-1].astype(bool)
        if len(p.pace)<2 or len(q.pace)<2 or not (q.full[group]&p.full[group]).all():
            return None
        z=p.pace[0]
        if (free[z] and q.pace[-1]==z and p.pace[group[p.pace]][-1]==j and
                q.y[z]<q.y[j] and p.y[z]>p.y[j]):
            return z
    elif key=='A':
        if p.base.sum()<2 or not valid[p.base].all() or p.first[p.base[p.first]][-1]!=j:
            return None
        choices=free&p.active&(p.x>p.x[p.base].max())&(q.x<q.x[p.base].min())
        if choices.any():
            return p.first[choices[p.first]][0]
    elif valid[j]:
        opt=np.flatnonzero(free&p.passed&~q.passed&(p.x>p.x[j])&(q.x<q.x[j]))
        if len(opt)==1:
            return opt[0]


def recover(d,p,key,j,sale,level):
    if key=='B':
        return p.full[j] and p.full[level] and p.y[j]>p.y[level]
    return p.valid[j] and p.valid[level] and p.x[j]>p.x[level]

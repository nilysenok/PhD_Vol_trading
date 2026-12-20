import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    out=p.base.copy()
    i=p.day
    known,short,long,bend=d['bond'][i]
    if not known or key in 'ABCJ' and bend<=0 or key in 'DE' and min(short,long)<=0:
        return out
    close=d['c'][i-3:i].round(12)
    full=d['fresh'][i-3:i].all(0)&(np.isfinite(close)&(close>0)).all(0)&p.valid
    if full.sum()<9:
        return out
    owners=held[-1]
    growth=close[1:]>close[:-1]
    previous,current=(growth&full).sum(1)
    if key in 'ADG':
        if current*2>full.sum():
            return out
        remove=full&out&~owners&p.active
    elif key in 'BEI':
        ratio=(close[2,full]/close[1,full]).round(12)
        if np.round(np.median(ratio),12)<=1:
            return out
        remove=full&out&owners&p.active&(close[2]<=close[:2].max(0))
    else:
        if current>=previous:
            return out
        stale=np.flatnonzero(full&out&~owners)
        good=full&~out&~owners&p.passed&p.active&growth.all(0)
        choices=p.first[:3][good[p.first[:3]]]
        if not len(stale) or not len(choices):
            return out
        remove=stale[np.argmin(p.x[stale])]
        if key!='J':
            out[choices[0]]=True
            trace[choices[0]]=2
    trace[remove]=1
    out[remove]=False
    return out

import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    out=p.base.copy()
    i=p.day
    known,short,slope,long=d['bond'][i]
    if not known:
        return out
    if key in 'ABCJ' and (slope<=0 or long<=0):
        return out
    if key in 'DE' and short<=0:
        return out
    close=d['c'][i-3:i].round(12)
    x=d['hh'][i-2:i].round(12)
    full=d['fresh'][i-3:i].all(0)&(np.isfinite(close)&(close>0)).all(0)
    full&=(np.isfinite(x)&(x>0)).all(0)
    if full.sum()<9:
        return out
    owners=held[-1]
    pool=np.flatnonzero(full)
    if key in 'ADG':
        day=np.zeros(17)
        day[pool]=(close[-1,pool]/close[-2,pool]).round(12)
        remove=full&out&~owners&p.active&(day<=np.round(np.median(day[pool]),12))
    elif key in 'BEI':
        opening=d['hour_o'][i-1,0].round(12)
        lost=(close[1]>close[0])&(opening>0)&(opening<=close[0])
        remove=full&out&owners&p.active&lost
    else:
        stale=np.flatnonzero(full&out&~owners&(p.x<1))
        rec=np.flatnonzero(full&(x==1).all(0))
        if not len(stale) or len(rec)!=1:
            return out
        j=rec[0]
        if out[j] or owners[j] or j not in p.first[:3] or not (p.active[j] and p.passed[j]):
            return out
        remove=stale[np.argmin(p.x[stale])]
        if key!='J':
            out[j]=True
            trace[j]=2
    trace[remove]=1
    out[remove]=False
    return out

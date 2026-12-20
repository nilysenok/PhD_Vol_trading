import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    out=p.base.copy()
    i=p.day
    known,short,slope,long=d['bond'][i]
    if not known:
        return out
    close=d['c'][i-3:i].round(12)
    full=d['fresh'][i-3:i].all(0)&(np.isfinite(close)&(close>0)).all(0)&p.valid
    if full.sum()<9:
        return out
    owners=held[-1]
    pool=np.flatnonzero(full)
    if key in 'ADG':
        if key!='G' and short<=0 or key=='A' and slope>=0:
            return out
        valid=full&out&~p.prev&p.active&~owners
        remove=np.zeros(17,bool)
        for group in (close[2]>close[1],close[2]<close[1]):
            ranked=p.first[(valid&group)[p.first]]
            remove[ranked[1:]]=True
    elif key in 'BEI':
        if short>0:
            return out
        day=np.zeros(17)
        day[pool]=(close[-1,pool]/close[-2,pool]).round(12)
        median=np.round(np.median(day[pool]),12)
        if median>=1:
            return out
        retain=((key=='E')|(long<0))&((key=='I')|(day>median))
        remove=full&out&owners&p.active&(day<1)&~retain
    else:
        if key!='F' and slope>=0:
            return out
        stale=np.flatnonzero(full&out&~p.active&d['k'][i-2])
        good=full&~out&~owners&p.passed&p.active&(close[2]>close[:2].max(0))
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

import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    out=p.base.copy()
    i=p.day
    known,rate,vol=d['ru'][i]
    if not known:
        return out
    close=d['c'][i-3:i].round(12)
    x=d['hh'][i-3:i].round(12)
    full=d['fresh'][i-3:i].all(0)&(np.isfinite(close)&(close>0)).all(0)
    full&=(np.isfinite(x)&(x>0)).all(0)
    if full.sum()<9:
        return out
    pool=np.flatnonzero(full)
    day=np.zeros(17)
    day[pool]=np.round(close[-1,pool]/close[-2,pool],12)
    median=np.round(np.median(day[pool]),12)
    owned=held[-1]
    if key in 'ADG':
        if key!='G' and rate<=0 or key!='D' and vol>=0:
            return out
        falling=np.flatnonzero(out&full&owned&p.active&(day<1))
        if len(falling)<2:
            return out
        remove=falling[np.argmin(day[falling])]
    elif key in 'BEI':
        if rate<=0 or (key=='E' or vol>0) and (key=='I' or median>=1):
            return out
        remove=out&~p.prev&p.active&full&~owned
    else:
        if key!='F' and vol>=0:
            return out
        stale=np.flatnonzero(out&~owned&full&(day<median))
        prior=pool[np.argmax(x[:2,pool],axis=1)]
        ok=full&~out&~owned&p.passed&p.active&(day>median)
        ok&=np.isin(np.arange(17),prior)&np.isin(np.arange(17),p.first[:3])
        fresh=np.flatnonzero(ok)
        if not len(fresh) or not len(stale):
            return out
        remove=stale[np.argmin(day[stale])]
        if key!='J':
            j=fresh[np.argmax(p.x[fresh])]
            out[j]=True
            trace[j]=2
    trace[remove]=1
    out[remove]=False
    return out

import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    out=p.base.copy()
    i=p.day
    known,rate,prev,vol=d['ru'][i]
    if not known:
        return out
    close=d['c'][i-4:i].round(12)
    full=d['fresh'][i-4:i].all(0)&(np.isfinite(close)&(close>0)).all(0)&p.valid
    if full.sum()<9:
        return out
    owners=held[-1]
    pool=np.flatnonzero(full)
    recovery=prev<0<vol
    if key in 'ADG':
        if rate>0 or key!='D' and not recovery:
            return out
        day=(close[-1,pool]/close[-2,pool]).round(12)
        stale=pool[(out&~owners)[pool]&(day<1)]
        ok=full&~out&~owners&p.passed&p.active&(p.x==1)
        ok&=(close[-1]>close[:-1].max(0))&np.isin(np.arange(17),p.first[:3])
        fresh=np.flatnonzero(ok)
        if not len(fresh) or not len(stale):
            return out
        remove=stale[np.argmin((close[-1,stale]/close[-2,stale]).round(12))]
        if key!='G':
            out[fresh[0]]=True
            trace[fresh[0]]=2
    elif key in 'BEI':
        if rate>0:
            return out
        move=(close[1,pool]/close[0,pool]).round(12)
        up=pool[np.argsort(-move,kind='stable')]
        if (move>1).sum()>=2 and (key=='I' or (key=='E' and vol>0) or recovery):
            j=up[1]
            if close[1,j]>close[2,j]<close[3,j]:
                return out
        remove=out&p.prev&~owners&p.active&d['k'][i-2]&full
    else:
        if rate<=0 or (key!='J' and vol>=0) or (key=='C' and prev>=0):
            return out
        group=full&p.active&~d['k'][i-2]&(close[-1]>close[-2])
        if group.sum()<2:
            return out
        remove=group&out&~owners
    trace[remove]=1
    out[remove]=False
    return out

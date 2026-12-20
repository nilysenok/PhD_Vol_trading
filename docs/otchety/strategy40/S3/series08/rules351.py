import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    out=p.base.copy()
    i=p.day
    known,earlier,last=d['ru'][i]
    if not known:
        return out
    close=np.round(d['c'][i-3:i],12)
    full=p.valid&d['fresh'][i-3:i].all(0)&(np.isfinite(close)&(close>0)).all(0)
    if full.sum()<9:
        return out
    day=np.zeros(17)
    day[full]=np.round(close[-1,full]/close[-2,full],12)
    owners=held[-1]
    eligible=p.prev&out&full&p.active
    if key in 'ADG':
        if key!='G' and (last<=0 or (key=='A' and earlier<=0)):
            return out
        growth=((close[1:]>close[:-1])&full).sum(1)
        if growth[0]<=growth[1]:
            return out
        remove=eligible&~owners
    elif key in 'BEI':
        if key!='E' and last<=0 and (key=='I' or earlier>0):
            return out
        fallen=(day<1)&full
        remove=eligible&owners&(2*(fallen.sum()-fallen.astype(int))>full.sum()-1)
    else:
        if key!='F' and min(last,earlier)<=0:
            return out
        done=np.flatnonzero(full&out&~p.active&d['k'][i-2]&(day<1))
        if not len(done):
            return out
        remove=done[np.argmin(day[done])]
        choices=full&~out&~owners&p.passed&p.active&(day<1)&(day>day[remove])
        new=np.flatnonzero(choices&np.isin(np.arange(17),p.first[:3]))
        if not len(new):
            return out
        if key!='J':
            j=new[np.argmax(day[new])]
            trace[j]=2
            out[j]=True
    trace[remove]=1
    out[remove]=False
    return out

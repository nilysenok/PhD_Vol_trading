import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    out=p.base.copy()
    i=p.day
    known,earlier,last=d['ru'][i]
    if not known:
        return out
    close=d['c'][i-4:i].round(12)
    x=d['hh'][i-3:i].round(12)
    full=d['fresh'][i-4:i].all(0)&(np.isfinite(close)&(close>0)).all(0)
    full&=(np.isfinite(x)&(x>0)).all(0)
    if full.sum()<9:
        return out
    stock=np.flatnonzero(full)
    ranks=np.zeros_like(x,int)
    ranks[:,stock]=np.argsort(np.argsort(-x[:,stock],axis=1,kind='stable'),axis=1)
    owners=held[-1]
    turn=earlier>0 and last<0
    if key in 'ADG':
        if key=='A' and not turn or key=='D' and last>=0:
            return out
        remove=full&out&~owners&p.active&(ranks[1]>ranks[0])&(ranks[2]>ranks[0])
    elif key in 'BEI':
        med=np.median(np.round(close[-1,stock]/close[-2,stock],12))
        if (key!='E' and not turn) or np.round(med,12)>=1:
            return out
        done=np.flatnonzero(full&out&~p.active&d['k'][i-2])
        good=full&~out&~owners&p.passed&p.active&(ranks[2]==0)&(ranks[1]>0)
        new=np.flatnonzero(good&np.isin(np.arange(17),p.first[:3]))
        if not len(new) or not len(done):
            return out
        remove=done[np.argmin(p.x[done])]
        if key!='I':
            trace[new[0]]=2
            out[new[0]]=True
    else:
        remove=full&out&owners&p.active&(close[-1]<close[-2])
        if key=='F' or (key=='C' and last<0):
            remove&=close[-2]<=close[0]
    trace[remove]=1
    out[remove]=False
    return out

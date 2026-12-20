import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    out=p.base.copy()
    i=p.day
    known,earlier,last,anchor=d['bond'][i]
    if not known:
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
        if last<0 and (key=='D' or key=='A' and earlier>0):
            return out
        remove=full&out&~owners&p.active&(close[1]>close[0])&(close[2]<close[1])
    elif key in 'BEI':
        if key!='I' and (last<=0 or key=='B' and earlier<=0):
            return out
        previous=d['k'][i-2]
        if not (full&out&~p.active&previous).any():
            return out
        remove=full&out&p.active&~previous&(close[2]>close[1])
    else:
        if key!='F' and not earlier<0<last:
            return out
        day=(close[-1,pool]/close[-2,pool]).round(12)
        stale=pool[(out&~owners)[pool]&(day<1)]
        if not len(stale):
            return out
        assert 1<=anchor<i
        past=d['c'][anchor-1:anchor+1].round(12)
        then=np.flatnonzero(d['fresh'][anchor-1:anchor+1].all(0)&(np.isfinite(past)&(past>0)).all(0))
        if len(then)<9:
            return out
        move=(past[1,then]/past[0,then]).round(12)
        j=then[np.argmax(move)]
        if move.max()<=1 or not full[j] or out[j] or owners[j] or j not in p.first[:3]:
            return out
        if not (p.active[j] and p.passed[j]):
            return out
        remove=stale[np.argmin((close[-1,stale]/close[-2,stale]).round(12))]
        if key!='J':
            out[j]=True
            trace[j]=2
    trace[remove]=1
    out[remove]=False
    return out

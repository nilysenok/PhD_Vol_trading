"""Yesterday's majority, post-correction recovery and the leaders of the day before."""
import numpy as np


def features(g):
    n,m = g['k'].shape
    panel = g['c'].reshape(-1,9,m)
    d = np.where(np.isfinite(panel).all(1),panel[:,8],np.nan)
    ch = np.diff(d,axis=0,prepend=np.nan)
    down = (ch<0).sum(1)[:,None]-(ch<0)
    up = (ch>0).sum(1)[:,None]-(ch>0)
    a,b,c = (np.zeros(d.shape,bool) for _ in 'ABC')
    for day in range(1,len(d)):
        lo = max(1,day-5)
        window = down[lo:day]>=9
        a[day] = (window&(ch[lo:day]>0)).any(0)
        for j in np.flatnonzero(window.any(0)):
            fall = lo+np.where(window[:,j])[0][-1]
            b[day,j] = (ch[fall,j]<0 and d[day-1,j]>=d[fall-1,j]
                        and (d[day-1]<d[fall-1]).sum()>=9)
        if day<22:
            continue
        scores = d[day-2]/d[day-22]
        order = np.argsort(-scores,kind='stable')
        ordered = order[np.isfinite(scores[order])]
        for j in np.where(ch[day-1]>0)[0]:
            top = ordered[ordered!=j][:3]
            v = ch[day-1,top]
            c[day,j] = len(v)==3 and np.isfinite(v).all() and (v<=0).sum()>=2
    regime = (up>=9).astype(int)-(down>=9)
    return a,b,c,np.vstack((np.zeros((1,m),int),regime[:-1])),(ch<0).sum(1)>=9


def plan(g):
    a,b,c,_,_ = features(g)
    out = {k:np.zeros_like(g['k']) for k in 'ABC'}
    for j in range(g['k'].shape[1]):
        active = False
        count = 0
        admit = hold = block = False
        for t,k in enumerate(g['k'][:,j]):
            if not g['right'][t,j]:
                active = False
                count = 0
                admit = hold = block = False
                continue
            if np.isfinite(g['o'][t,j]):
                if k:
                    if not active:
                        count += 1
                        block = count>1 and c[t//9,j]
                    admit |= count==1 or a[t//9,j]
                    hold = True
                else:
                    hold &= b[t//9,j]
                    admit = False
                active = k
            out['A'][t,j] = admit
            out['B'][t,j] = hold
            out['C'][t,j] = active and not block
    return out

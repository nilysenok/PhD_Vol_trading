"""Calendar opening premium and midpoint tests at the start of a right."""
import numpy as np
import author70


def plan(g):
    o,c,r = g['o'],g['c'],g['right']
    base = g['k']&r
    a,b,h = [np.zeros_like(r) for _ in range(3)]
    for j in range(r.shape[1]):
        past = []
        first,rule,waiting = False,False,None
        for i in range(len(o)):
            if i%9==0:
                first = i>0 and r[i,j] and not r[i-1,j]
                ready = first and len(past)>=3
                rule = ready and sorted(past[-3:])[1]>1
                if first and np.isfinite(o[i,j]+c[i-1,j]):
                    past.append(o[i,j]/c[i-1,j])
            if not base[i,j]:
                waiting = None
                continue
            if waiting is None:
                if not np.isfinite(c[i,j]):
                    continue
                waiting = c[i,j]
                wa,wh = rule,ready
                wb = i%9!=0 and o[i,j]>c[i-1,j]
                middle = (o[i,j]+c[i-1,j])/2
            if c[i,j]>waiting:
                wa,wh = False,False
            if c[i,j]<=middle:
                wb = False
            a[i,j],h[i,j],b[i,j] = not wa,not wh,not wb
    return dict(A=a,H=h,B=b,J=base,C=base)


def execute(g,k,delays,target):
    x = author70.execute(g['o'],target,g['right'],g['month'],*delays)
    w = x['held'].astype(float)
    if k in 'AH':
        return x,w
    w *= .5
    for j in range(w.shape[1]):
        orders = np.flatnonzero(x['orders'][:,j]>0)
        starts = np.flatnonzero(x['fills'][:,j]>0)
        ends = np.r_[np.flatnonzero(x['fills'][:,j]<0),len(w)]
        history = []
        for i,z in zip(starts,ends):
            u = orders[np.searchsorted(orders,i)-1]
            realized = g['o'][i,j]/g['c'][u,j]
            veto = k=='C' and len(history)>=5 and realized>sorted(history[-5:])[2]
            history.append(realized)
            t = i+1
            if veto or t>=z or not np.isfinite(g['o'][t,j]) or not g['right'][t,j]:
                continue
            last = t-1-int(t%9!=0)
            if (g['k'][last,j] and g['month'][t]==g['month'][i]
                and not (x['orders'][i-1:last+1,j]<0).any()):
                w[t:z,j] = 1
    return x,w

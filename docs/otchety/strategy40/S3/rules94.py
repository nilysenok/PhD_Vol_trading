import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win


def stable(x):
    w = win(x,5)
    lows = np.flatnonzero((w[:,2,None]<w[:,[0,1,3,4]]).all(1))+2
    return (len(lows)>=2 and len(x)-1-lows[-1]>=5 and x[lows[-1]]>x[lows[-2]]
            and min(x[lows[-1]+1:])>x[lows[-1]])


def plan(f,g):
    m = np.where(g['aligned'],g['lag_index'],np.nan)
    a,b,c,p = np.ones((4,*f.fresh.shape),bool)
    for i in range(20,len(m)):
        if i>=39 and np.isfinite(m[i-39:i+1]).all() and not stable(m[i-39:i+1]):
            a[i] = False
        q = m[i-20:i+1]
        if not np.isfinite(q).all():
            continue
        p[i] = q[-1]>q[0]
        if i>20:
            ok = f.fresh[i-1]&f.fresh[i-21]
            up = f.close[i-1,ok]>f.close[i-21,ok]
            b[i] = not (len(up)>=12 and p[i,0] and up.mean()<.5)
        old,new = np.diff(np.log(q)).reshape(2,10)
        c[i] = not (new.sum()>max(0,old.sum())+1e-12 and new.std()>old.std()+1e-12)
    gate = np.repeat(a,9,axis=0)
    for j in range(gate.shape[1]):
        t = np.flatnonzero(np.isfinite(g['o'][:,j]))
        if len(t)>20:
            gate[t[20:],j] |= g['c'][t[20:],j]>win(g['h'][t[:-1],j],20).max(1)
    return {},dict(A=gate,B=b,C=c,P=p)

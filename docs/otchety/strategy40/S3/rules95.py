from liquid import prepare,calculate
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win


def signal(t,h,l,c,v):
    go,ok = {},{}
    def pad(b):
        return np.pad(b,(len(c)-len(b),0))
    def higher(a,b):
        return b>a*(1+1e-10)
    for k,m in [('A',18),('C',27)]:
        ok[k] = pad(np.isfinite(win(v,m)).all(1))
    price = win((h+l+c)/3,18).reshape(-1,2,9)
    z = win(v,18).reshape(-1,2,9)
    go['A'] = pad(higher(*((price*z).sum(2)/z.sum(2)).T))
    go['A2'] = pad(higher(*price.mean(2).T))
    rank = np.full(len(v),np.nan)
    for hour in range(9):
        j = np.flatnonzero(t%9==hour)
        if len(j)>20:
            bars = win(v[j],21)
            rank[j[20:]] = np.where(np.isfinite(bars).all(1),
                                     1+(bars[:,:-1]<bars[:,[-1]]).sum(1),np.nan)
    r = win(np.diff(np.log(c)),9)
    w = win(rank[1:],9)
    ok['B'] = pad(np.isfinite(w).all(1))
    go['B'] = pad((r*w).sum(1)>1e-12)
    go['B2'] = pad(r.sum(1)>1e-12)
    z = win(v,27)
    p = win(c,27)
    right = z.cumsum(1)
    left = right-z
    q = z.sum(1,keepdims=True)/3
    levels = []
    for i in range(3):
        part = np.maximum(0,np.minimum(right,q*(i+1))-np.maximum(left,q*i))
        levels.append((part*p).sum(1)/q[:,0])
    go['C'] = pad(higher(levels[0],levels[1])&higher(levels[1],levels[2]))
    a,b,d = p.reshape(-1,3,9).mean(2).T
    go['C2'] = pad(higher(a,b)&higher(b,d))
    return go,ok


def plan(f,g):
    return calculate(g,signal)

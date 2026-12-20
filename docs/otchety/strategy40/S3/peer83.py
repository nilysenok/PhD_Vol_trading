import numpy as np


def signals(o,h,l,c,k,end):
    out = {key:(np.zeros_like(k),~k) for key in ('A','A2','B','B2','C','C2')}
    def lower(i,n):
        prev = slice(i+1-2*n,i+1-n)
        cur = slice(i+1-n,i+1)
        return max(h[cur])<max(h[prev]) and min(l[cur])<min(l[prev])
    for t in np.flatnonzero(k):
        if t==0 or not k[t-1]:
            for up,off in out.values():
                up[t] = True
            observe = False
            continue
        if end[t] and t>=8:
            if observe:
                out['A'][1][t] = min(l[t-8:t+1])<support
            observe = c[t]<min(c[t-8:t])
            out['A2'][1][t] = observe
            support = min(l[t-8:t+1])
        if t>=18:
            q = sorted(np.diff(np.log(c[t-18:t+1])))[4]
            out['B2'][1][t] = q<0
            out['B'][1][t] = q<0 and c[t]<c[t-18]
        if t>=53 and lower(t,9):
            out['C2'][1][t] = True
            out['C'][1][t] = lower(t,27)
    return out

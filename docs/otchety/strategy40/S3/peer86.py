from statistics import median,pstdev
from math import log
import numpy as np


def measures(g,f):
    arr = np.full((len(f.ds),17,6),np.nan)
    for t in np.where(f.row&f.reset)[0]:
        for j in range(17):
            d = np.flatnonzero(f.fresh[:t,j])
            if len(d)<64 or d[-1]!=t-1:
                continue
            y = f.close[d[-64:],j]
            sd = pstdev(log(b/a) for a,b in zip(y,y[1:]))
            slopes = []
            for block in (0,21,42):
                v = y[block:block+22]
                slopes.append(sum((10.5-k)*log(v[21-k]/v[k]) for k in range(11))/885.5)
            arr[t,j,0] = median(slopes)/sd if sd>1e-12 else np.nan
            arr[t,j,1] = max(y[58],y[63])<y[60]
            arr[t,j,2] = max(y[42:63])<y[63]
            arr[t,j,3:] = [log(y[k+21]/y[k]) for k in (0,21,42)]
    return np.round(arr,10)


def selection(key,t,held,pending,old,g,stats):
    out = [i for i in range(17) if held[i] and not pending[i] and not g['right'][t,i] and g['k'][t-1,i]]
    new = [i for i in range(17) if g['right'][t,i] and not g['right'][t-1,i] and
           not held[i] and g['k'][t-1,i]]
    agreed = []
    for i,j in zip(out,new):
        a,b = stats[t//9,i],stats[t//9,j]
        if ((key=='A' and b[0]>0 and a[0]<b[0]) or
            (key=='B' and a[1]+b[2]==2) or
            (key=='C' and b[5]>0 and all(b[k]>a[k] for k in range(3,6)))):
            agreed.append((i,j))
    return np.array([k in out and k not in [i for i,j in agreed] for k in range(17)]),agreed

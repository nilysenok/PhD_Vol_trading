import numpy as np
from math import log


def chosen(pairs,close,opening,hh,changed):
    def slope(j):
        if not np.isfinite(close[:,j]).all():
            return np.nan
        return min(sum((10.5-i)*log(close[b+21-i,j]/close[b+i,j]) for i in range(11))/885.5
                   for b in (0,21,42))
    a,b,c = [],[],[]
    budget = 2-(changed-len(pairs)*2)
    for i,j in sorted(pairs,key=lambda q:(-hh[q[1]],q[1])):
        if round(21*(slope(j)-slope(i)),12)<.001:
            a.append((i,j))
        if budget<2:
            b.append((i,j))
        budget -= 2
        scores = [sum(int(close[-k,r]>close[-k-7,r]) for k in (1,8,15)) for r in (i,j)]
        if scores[0]==scores[1] and scores[0]>0:
            s = [sum(abs(log(opening[-k,r]/close[-k-1,r])) for k in range(1,22)) for r in (i,j)]
            if all(x>0 for x in s):
                c.append((i,j))
    return dict(A=a,B=b,C=c)

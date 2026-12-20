"""Scalar recurrence with analytical differences of simple averages."""
import numpy as np


def signals(o,h,l,c,end):
    t = np.where(np.isfinite(c))[0]
    x = np.log(c[t])
    p,hi,lo = c[t],h[t],l[t]
    f = m = s = x[0]
    rising = False
    ans = {k:[] for k in ('A','A2','B','B2','C','C2')}
    e = 1e-12
    for i,y in enumerate(x):
        old = f-m
        df,dm,ds = (y-f)/5,(y-m)/23,(y-s)/68
        f,m,s = f+df,m+dm,s+ds
        if i>=135:
            d = (y-x[i-45])/45
            a = x[i-44:i+1].mean()-x[i-134:i+1].mean()
            ans['A'].append((a>e,d < -e and (y-x[i-135])/135 < -e))
            ans['A2'].append((d>e,d < -e))
            up = p[i]>max(hi[i-50:i])
            down = p[i]<min(lo[i-50:i])
            votes = sum(int(p[i-k]>p[i-k-45]) for k in (0,45,90))
            ans['B'].append((up and votes>=2,down))
            ans['B2'].append((up,down))
            ans['C'].append((rising and m-f>e and f-m-old>e and y-x[i-45]>e,dm < -e and m-f>e))
            ans['C2'].append((dm>e,dm < -e))
        rising = ds>e
    return {k:(t[135:],*np.array(v).T) for k,v in ans.items()}

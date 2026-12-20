import numpy as np
import pandas as pd


def signals(l,c,k,right):
    support = pd.Series(l).rolling(9).min()
    rising = (support>support.shift(9)).values
    recovery = rising&~np.r_[False,rising[:-1]]
    a,b,p = np.zeros((3,len(k)),bool)
    start = np.flatnonzero(k&~np.r_[False,k[:-1]])
    stop = np.flatnonzero(~k&np.r_[False,k[:-1]])
    for i,t in zip(start,np.r_[stop,len(k)]):
        a[i] = True
        a[i+1:t] = np.logical_and.accumulate(rising[i+1:t])
        anchor = i
        record = c[i]
        last = -10
        for j in range(i,t):
            if c[j]>record and l[j]>l[anchor]:
                anchor = j
            record = max(record,c[j])
            if c[j]<l[anchor] and c[j]<c[anchor]:
                break
            b[j] = True
        for j in range(i,t):
            if not right[j]:
                last = -10
            elif recovery[j]:
                last = j
            p[j] = rising[j] and j-last<=8
    return dict(A=a,B=b,C=p)

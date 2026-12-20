import numpy as np


def score(close,on):
    p = np.log(close)
    base = p[43:106]
    sd = np.std(np.diff(base))
    a = (p[-1]-base.max())/sd if sd>1e-12 else 0.
    b = np.cumprod(close[85:][::-1]>close[22:85].max()).sum()
    c = (p[106:].min()-p[85:106].min())/21 if close[-1]>close[105] else 0.
    return a,b,c

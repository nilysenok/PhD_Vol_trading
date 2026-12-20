import pandas as pd
import numpy as np


def plan(f,g):
    x = pd.DataFrame(g['c'])
    fast = np.zeros_like(g['k'])
    joined = np.zeros_like(fast)
    for j in x.columns:
        p = x[j].dropna()
        fast[:,j] = (p.diff(9)>0).astype(int).reindex(x.index).ffill().fillna(0).to_numpy()
        allow = False
        for i in range(len(x)):
            if not g['k'][i,j] or not g['right'][i,j]:
                allow = False
            elif fast[i,j] and np.isfinite(g['c'][i,j]):
                allow = True
            joined[i,j] = allow
    b = np.where(g['k'],fast,False)
    return dict(F=fast,A=joined,B=b),{'C':('K1','F')}

import numpy as np
import pandas as pd
from liquid import calculate


def signal(t,h,l,c,v):
    def total(a,span):
        return pd.Series(a).rolling(span).sum().to_numpy()
    def rising(x):
        return x>np.roll(x,9)*(1+1e-10)
    rank = np.ones(len(c))
    for j in range(1,21):
        for hour in range(9):
            use = np.where(t%9==hour)[0]
            prev = np.roll(v[use],j)
            prev[:j] = np.nan
            rank[use] += np.where(np.isfinite(prev)&np.isfinite(v[use]),prev<v[use],np.nan)
    ranks = total(rank,9)
    log = np.log(c/np.roll(c,1))
    avg = (h+l+c)/3
    ans = dict(A=rising(total(avg*v,9)/total(v,9)),A2=rising(total(avg,9)),
               B=total(log*rank,9)>1e-12,B2=total(log,9)>1e-12)
    valid = dict(B=np.isfinite(ranks),A=np.isfinite(total(v,18)),C=np.isfinite(total(v,27)))
    ii = np.arange(27)+np.arange(len(c)-26)[:,None]
    for lab,amount in [('C',v),('C2',np.ones_like(v))]:
        size = amount[ii]
        price = c[ii]
        cumulative = np.cumsum(size,axis=1)
        whole = (price*size).sum(1)
        def first(x):
            used = np.minimum(cumulative,cumulative[:,[-1]]*x/3)
            return (np.diff(used,axis=1,prepend=0)*price).sum(1)
        l1,l2 = first(1),first(2)
        ans[lab] = np.r_[np.zeros(26,bool),((l2-l1)>l1*(1+1e-10))&
                            ((whole-l2)>(l2-l1)*(1+1e-10))]
    return ans,valid


def plan(f,g):
    return calculate(g,signal,False)

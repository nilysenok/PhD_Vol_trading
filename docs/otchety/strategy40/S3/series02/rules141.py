"""Separate stability of a challenger from mechanically retaining more incumbents."""
import numpy as np


def score(d):
    x = d['hh'].round(12)
    valid = np.isfinite(x)&d['fresh']
    seq = sorted(np.flatnonzero(valid[-1]&(x[-1]>0)),key=lambda j:-x[-1,j])
    old = d['right'][-1]
    add = [j for j in seq[:3] if not old[j]]
    lost = [j for j in seq[3:] if old[j]]
    pairs = list(zip(lost,add))
    base = np.where(valid[-1],0.,np.nan)
    base[seq[:3]] = 1.
    ans = {k:base.copy() for k in 'ABCHGJ'}
    for i,j in pairs:
        weekly = (valid[-5:,[i,j]].all() and len(x)>=5 and
                  min(x[-5:,j])>max(x[-5:,i]))
        common = np.flatnonzero(valid[:-1,i]&valid[:-1,j])
        twice = len(common)>0 and x[common[-1],j]>x[common[-1],i] and x[-1,j]>x[-1,i]
        z = d['c'][d['fresh'][:,j],j]
        assert len(z)>=126 and np.round(z[-1]/z[-126:].max(),12)==x[-1,j]
        dropped = (len(z)>=127 and x[-1,j]>x[-1,i] and
                   np.round(z[-1]/z[-127:].max(),12)<=x[-1,i])
        for k,keep in zip('ABC',(not weekly,not twice,dropped)):
            if keep:
                ans[k][i],ans[k][j] = 1.,0.
    for key,ref in zip('ABC','HGJ'):
        size = sum(ans[key][i]==1 for i,j in pairs)
        for i,j in sorted(pairs)[:size]:
            ans[ref][i],ans[ref][j] = 1.,0.
    return ans

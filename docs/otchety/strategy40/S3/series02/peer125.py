"""Segment decomposition and closed-form daily confirmation dates."""
import numpy as np
import pandas as pd


def plan(g):
    rights = g['right'][8::9]
    k = g['k'][8::9]
    low = g['l'].reshape(-1,9,17).min(1)
    price = g['c'][8::9].copy()
    price[np.isnan(low)] = np.nan
    broken = price<pd.DataFrame(low).rolling(5).min().shift().to_numpy()
    out = {key:np.zeros_like(g['k']) for key in 'ABCH'}
    for j in range(17):
        dif = np.diff(np.r_[0,g['k'][:,j]&g['right'][:,j],0])
        for a,b in zip(np.flatnonzero(dif==1),np.flatnonzero(dif==-1)):
            bars = np.flatnonzero(np.isfinite(g['o'][a:b,j]))+a
            if not len(bars):
                continue
            first = bars[0]//9
            pair = np.setdiff1d(np.where(rights[first])[0],[j])
            valid = np.all(rights[:first]==rights[first],axis=1)
            use = np.logical_and.accumulate(valid[::-1])[::-1]&np.all(k[:first,pair],axis=1)
            if len(pair)!=2 or not use.any():
                for x in out.values():
                    x[bars[0]:b,j] = True
                continue
            start = np.flatnonzero(use&~np.r_[False,use[:-1]])[-1]
            ix,iy = pair
            for day in np.unique(bars//9):
                prev = day-1
                ok = []
                if not rights[first:day+1,pair].all():
                    ok = list(out)
                elif (~k[start:day,pair]).any():
                    ok.append('H')
                    group = [ix,iy,j]
                    base = price[start,group]
                    last = price[prev,group]
                    if np.isfinite(base).all() and np.isfinite(last).all():
                        change = last/base
                        if change[2]>np.median(change[:2]):
                            ok.append('A')
                        x,y = k[prev,pair]
                        strict = (x and not y and change[1]<change[0]) or (y and not x and change[0]<change[1])
                        rel = price[start:day,j]/np.sqrt(price[start:day,ix]*price[start:day,iy])
                        if not strict or (len(rel)>1 and rel[-1]>max(z for z in rel[:-1] if np.isfinite(z))):
                            ok.append('B')
                    left,right = [next(iter(np.where(broken[start:day,q])[0]),None) for q in pair]
                    if (left is None)!=(right is None):
                        ok.append('C')
                    elif left is not None and left!=right and not k[prev,ix if left<right else iy]:
                        ok.append('C')
                for key in ok:
                    out[key][bars[bars//9==day][0]:b,j] = True
    return out

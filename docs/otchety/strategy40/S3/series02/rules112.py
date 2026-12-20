"""One forward recurrence. At most one unfinished extension per instrument and rule."""
import numpy as np


def levels(g):
    c = g['c'].reshape(-1,9,g['k'].shape[1])
    daily = np.where(np.isfinite(c).all(1),c[:,8],np.nan)
    last = np.full_like(daily,np.nan)
    base = np.full_like(daily,np.nan)
    relative = np.zeros_like(daily,bool)
    for i in range(len(daily)):
        last[i] = np.where(np.isfinite(daily[i]),daily[i],last[i-1])
        if i and g['month'][i*9]==g['month'][i*9-1]:
            base[i] = base[i-1]
        elif i>=126:
            span = daily[i-126:i]
            good = np.isfinite(span).any(0)
            base[i,good] = np.nanmin(span[:,good],axis=0)
        if i>=2:
            ratios = daily[i-1]/daily[i-2]
            if np.isfinite(ratios).sum()>=9:
                median = np.nanmedian(ratios)
                relative[i] = (median<1)&(ratios>median)
    known = np.vstack([np.full_like(last[:1],np.nan),last])
    return daily,known,base,relative


def plan(g):
    daily,known,base,relative = levels(g)
    out = {k:g['k'].copy() for k in 'ABCH'}
    for j in range(g['k'].shape[1]):
        active = False
        prices = []
        rules = {}
        for i,k in enumerate(g['k'][:,j]):
            if not g['right'][i,j]:
                rules = {}
            c = g['c'][i,j]
            if not np.isfinite(c):
                for key in out:
                    out[key][i,j] = i>0 and out[key][i-1,j]
                continue
            prices = prices[-8:]+[c]
            if k:
                if not active:
                    anchor = None
                    if len(prices)==9:
                        for p in range(1,9):
                            if prices[p]>prices[p-1] and (p==1 or prices[p-1]<=prices[p-2]):
                                anchor = prices[p-1]
                if g['right'][i,j]:
                    rules = dict.fromkeys(out,True)
                active = True
                day = i//9
                continue
            if active:
                start = i//9
                active = False
            if not rules:
                continue
            d = i//9
            rules['A'] &= anchor is not None and c>anchor
            rules['B'] &= known[(i+1)//9,j]>=base[d,j]
            rules['C'] &= relative[d,j]
            rules['H'] &= not (i%9==8 and d>start and np.isfinite(daily[d,j]))
            for name in out:
                out[name][i,j] = rules[name]
    return out

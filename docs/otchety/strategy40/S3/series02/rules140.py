"""Use prices jointly observable only after both activations."""
from math import fsum
import numpy as np


def top(d):
    x = d['hh'][-1].round(12)
    good = d['fresh'][-1]&np.isfinite(x)
    order = sorted(np.flatnonzero(good&(x>0)),key=lambda j:-x[j])
    old = d['right'][-1]
    incoming = [j for j in order[:3] if not old[j]]
    outgoing = [j for j in sorted(np.where(old&good)[0],key=lambda j:-x[j]) if j not in order[:3]]
    selected = np.where(good,0.,np.nan)
    selected[order[:3]] = 1.
    base = selected.copy()
    for i,j in zip(outgoing,incoming):
        prec = np.where(~d['right'][:,i])[0]
        u = prec[-1]+1 if len(prec) else 0
        if d['fresh'][u,j] and d['fresh'][u,i]:
            price = np.log(d['c'][-1,[i,j]]/d['c'][u,[i,j]]).round(12)
            if price[0]>=price[1]:
                selected[i],selected[j] = 1.,0.
    return selected,base


def score(d):
    scores = {k:np.full(17,np.nan) for k in 'AHBG'}
    scores['C'],scores['J'] = top(d)
    k,c = d['h1k'],d['h1']
    idx = np.arange(len(c))
    latest = np.where((k[1:]&~k[:-1]),idx[1:,None],-1).max(0)
    ok = k[-1] & np.isfinite(c[-1]) & (latest>=0)&(latest<len(c)-1) & d['fresh'][-1]
    px = [v[np.isfinite(v)] for v in c.T]
    for j in np.flatnonzero(ok):
        prices = c[latest[j]:,j]
        prices = prices[np.isfinite(prices)]
        if len(prices)<2:
            continue
        n = min(len(prices)-1,45)
        lengths = [fsum(abs(np.log(v[-n:]/v[-n-1:-1]))) for u,v in enumerate(px)
                   if len(v)>n and d['fresh'][-1,u] and np.isfinite(c[-1,u])]
        if len(lengths)>=3 and np.median(lengths)>0:
            scores['B'][j] = np.log(prices[-1]/prices[-n-1:-1].max())/np.median(lengths)
            scores['G'][j] = np.log(prices[-1]/prices[:-1].max())
        values,own = [],[]
        for i in np.flatnonzero(ok):
            if i==j:
                continue
            t = max(latest[i],latest[j])
            valid = np.flatnonzero(np.isfinite(c[t:,i]+c[t:,j]))
            if len(valid)<2:
                continue
            start = t+valid[0]
            values.append(np.log(c[-1,j]/c[start,j])-np.log(c[-1,i]/c[start,i]))
            own.append(np.log(c[-1,j]/c[latest[j],j])-np.log(c[-1,i]/c[latest[i],i]))
        if values:
            scores['A'][j] = fsum(values)/len(values)
            scores['H'][j] = fsum(own)/len(own)
    return scores

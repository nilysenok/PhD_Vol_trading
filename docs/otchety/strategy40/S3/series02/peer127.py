import numpy as np
import pandas as pd
import peer70
import peer126


def features(g):
    out = peer126.features(g)
    v = out['turnover']
    freq = np.full_like(v,np.nan)
    for h in range(9):
        a = pd.DataFrame(v[h::9])
        for j in a.columns:
            x = a.loc[a[j]>0,j]
            freq[h::9,j] = (x<50e6).rolling(20).mean().reindex(a.index).ffill().shift().values
    if np.any(np.isnan(freq)&np.isfinite(g['o'])&g['right']):
        raise ValueError('missing clocks')
    return dict(out,freq=freq)


def plan(g):
    base = np.logical_and(g['right'],g['k'])
    sel = np.zeros_like(base)
    for j in range(base.shape[1]):
        d = np.diff(np.r_[False,base[:,j],False].astype(int))
        for left,right in zip(np.flatnonzero(d>0),np.flatnonzero(d<0)):
            ok = np.flatnonzero(np.isfinite(g['c'][left:right,j]))
            if len(ok) and g['freq'][left+ok[0],j]<.5:
                sel[left+ok[0]:right,j] = True
    return {key:sel if key in 'CL' else base for key in 'ABCHJDFL'}


def execute(g,k,delays,target):
    x = peer70.execute(g['o'],target,g['right'],g['month'],*delays)
    w = x['held'].astype(float)
    if k in 'CLDF':
        return x,w*(1 if k=='C' else .5)
    for j in range(w.shape[1]):
        for i in np.flatnonzero(w[:,j]):
            if x['fills'][i,j]>0:
                if k=='B':
                    w[i,j] = 1-g['freq'][i,j]*.75
                else:
                    w[i,j] = .5
                    source = np.where(x['orders'][:i,j]>0)[0][-1]
                    limit = i+5
                    month = g['month'][i]
                continue
            w[i,j] = w[i-1,j]
            if k=='B' or w[i,j]==1 or i>limit:
                continue
            known = i-2+int(i%9==0)
            invalid = (not g['right'][i,j] or month!=g['month'][i]
                       or (~target[source:known+1,j]).any() or -1 in x['orders'][source:known+1,j])
            if invalid or (k=='A' and np.nanmin(g['c'][source:known+1,j])<g['c'][source,j]):
                limit = i
            elif np.isfinite(g['o'][i,j]) and (k=='H' or g['q'][i,j]>=.5):
                w[i,j] = 1
    return x,w

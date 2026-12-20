"""Decide on prior failures at the same clock hour for each name."""
import numpy as np
import author70
import rules126


def features(g):
    out = rules126.features(g)
    v = out['turnover']
    freq = np.full_like(v,np.nan)
    for j in range(v.shape[1]):
        for h in range(9):
            slots = np.arange(h,len(v),9)
            ok = slots[v[slots,j]>0]
            prev = ok.searchsorted(slots)
            count = np.r_[0,np.cumsum(v[ok,j]<50e6)]
            b = prev[prev>=20]
            freq[slots[prev>=20],j] = (count[b]-count[b-20])/20
    if not np.isfinite(freq[np.isfinite(g['o'])&g['right']]).all():
        raise ValueError('incomplete previous clock')
    return dict(out,freq=freq)


def plan(g):
    base = g['k']&g['right']
    sel = np.zeros_like(base)
    armed = np.ones(base.shape[1],bool)
    active = ~armed
    for i,eligible in enumerate(base):
        armed |= ~eligible
        active &= eligible
        observe = eligible&armed&np.isfinite(g['o'][i])
        active[observe] = g['freq'][i,observe]<.5
        armed[observe] = False
        sel[i] = active
    return dict(A=base,B=base,C=sel,H=base,J=base,D=base,F=base,L=sel)


def execute(g,k,delays,target):
    x = author70.execute(g['o'],target,g['right'],g['month'],*delays)
    w = x['held'].astype(float)
    if k=='C':
        return x,w
    if k in 'DFL':
        return x,w/2
    for j in range(w.shape[1]):
        entries = np.where(x['fills'][:,j]>0)[0]
        ends = np.r_[np.where(x['fills'][:,j]<0)[0],len(w)]
        orders = np.where(x['orders'][:,j]>0)[0]
        for i,z in zip(entries,ends):
            if k=='B':
                w[i:z,j] = 1-.75*g['freq'][i,j]
                continue
            u = orders[np.searchsorted(orders,i)-1]
            w[i:z,j] = .5
            for t in range(i+1,min(i+6,z)):
                last = t-1-(t%9!=0)
                if g['month'][t]!=g['month'][i] or not g['right'][t,j]:
                    break
                if not g['k'][u:last+1,j].all() or (x['orders'][u:last+1,j]<0).any():
                    break
                if k=='A' and (g['c'][u:last+1,j]<g['c'][u,j]).any():
                    break
                if not np.isfinite(g['o'][t,j]) or (k!='H' and g['q'][t,j]<.5):
                    continue
                w[t:z,j] = 1
                break
    return x,w

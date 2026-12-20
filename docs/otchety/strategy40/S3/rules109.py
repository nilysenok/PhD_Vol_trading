import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
from states import carry


def plan(f,g):
    days = len(f.ds)
    state = dict(D=np.zeros_like(g['k']),F=np.zeros_like(g['k']))
    delayed = np.zeros_like(f.fresh)
    for j in range(17):
        t = np.flatnonzero(f.fresh[:,j])
        p = f.close[t,j]
        mean = win(p,20).mean(1)
        pos = np.searchsorted(t,np.arange(days))-20
        good = pos>=0
        stamp = np.zeros(days,bool)
        stamp[good] = p[pos[good]+19]>mean[pos[good]]+1e-12
        state['D'][:,j] = np.repeat(stamp,9)
        delayed[t[5:],j] = p[5:]>p[:-5]
        q = np.flatnonzero(np.isfinite(g['o'][:,j]))
        up = g['c'][q[36:],j]>win(g['h'][q[:-1],j],36).max(1)
        down = g['c'][q[36:],j]<win(g['l'][q[:-1],j],18).min(1)[18:]
        state['F'][:,j] = carry(len(g['k']),q[36:],up,down)
    active = g['k']
    start = np.maximum.accumulate(np.where(active&~np.vstack(
        (np.zeros_like(active[:1]),active[:-1])),np.arange(len(active))[:,None],-1),axis=0)
    seat = {k:np.zeros_like(f.seat) for k in ('B','B2','C','C2')}
    week = (f.ds.to_numpy(dtype='datetime64[D]').astype(int)+3)//7
    for i in np.flatnonzero(f.row):
        for key in ('C','C2'):
            keep = seat[key][i-1]&active[i*9-1]
            enter = delayed[i-1]&active[i*9-1]&~keep
            ix = np.flatnonzero(enter)
            sign = 1 if key=='C' else -1
            targets = ix[np.argsort(sign*start[i*9-1,ix],kind='stable')[:3-keep.sum()]]
            seat[key][i] = keep
            seat[key][i,targets] = True
        if week[i]==week[i-1] and f.row[i-1]:
            for key in ('B','B2'):
                seat[key][i] = seat[key][i-1]
            continue
        if i<61 or not g['aligned'][i-60:i+1].all():
            continue
        idx = g['lag_index'][i-60:i+1]
        x = np.diff(np.log(idx))
        if x.var()<=1e-14:
            continue
        q = np.flatnonzero(f.fresh[i-61:i].all(0))
        ret = np.diff(np.log(f.close[i-61:i,q]),axis=0)
        beta = (ret*(x-x.mean())[:,None]).mean(0)/x.var()
        own = ret[-20:].sum(0)
        residual = own-x[-20:].sum()*beta
        for key,val in [('B',np.minimum(own,residual)),('B2',own)]:
            rank = np.round(val/4,12)
            take = np.argsort(-rank,kind='stable')[:3]
            seat[key][i,q[take[rank[take]>.001]]] = True
    return state,seat

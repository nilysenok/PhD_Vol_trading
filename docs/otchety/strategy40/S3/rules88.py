import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
import pandas as pd


def plan(f,g):
    extra = np.zeros_like(f.seat)
    for i in np.where(f.row&f.reset&(f.seat.sum(1)<3))[0]:
        eligible = f.passed[i-1]&~f.seat[i]&np.isfinite(f.hh[i-1])
        if eligible.any():
            extra[i,np.argmax(np.where(eligible,f.hh[i-1],-np.inf))] = True
    spare = np.repeat(extra[f.start],9,axis=0)
    k = g['k']
    begin = k&~np.vstack((np.zeros((1,17),bool),k[:-1]))
    count = pd.DataFrame(begin&spare).groupby(g['month']).cumsum().values
    c = g['c']
    v = np.where(np.isfinite(c).reshape(-1,9,17).all(1),np.log(c[8::9]),np.nan)
    w = win(v,6,axis=0)
    total = w[:,:,-1]-w[:,:,0]
    valid = np.isfinite(w).all(2)
    a = valid&(total>.001)&((np.diff(w)>0).sum(2)>=3)
    idx = np.log(np.where(g['aligned'],g['lag_index'],np.nan))
    old = win(idx,6)
    market = np.where(np.isfinite(old).all(1),old[:,-1]-old[:,0],np.nan)
    z = valid&(total>market[:,None])&(np.diff(w[:,:,-3:])>0).all(2)
    def clock(daily):
        r = np.zeros_like(k)
        r[53::9] = daily
        last = np.maximum.accumulate(np.where(g['end'][:,None]&np.isfinite(c),
                                              np.arange(len(c))[:,None],-1),axis=0)
        return (last>=0)&r[last,np.arange(17)]
    return spare,{key:k&(g['right']|(spare&flag)) for key,flag in
                  [('A',clock(a)),('B',count>=2),('C',clock(z))]}

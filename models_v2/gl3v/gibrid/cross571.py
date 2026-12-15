"""K574. First observed exits on the longest complete ten-minute run."""
from math import fsum,log,log1p,sqrt
import numpy as np
import pandas as pd
from .krug513_515 import BREAK, KEY

COMMON = ['width_log','slots','exits','censor','end_move','mean_excess']
W = {5:COMMON,22:COMMON+['reversals','later_mean','later_second','exit_sign'],
     63:COMMON+['wait_mean','wait_second','excess_second']}
X = {5:'spread_cv',22:'direction_wait',63:'wait_amplitude'}
T = {k:name+'_null' for k,name in X.items()}
OK = {k:f'cross{k}_ready' for k in W}
COLUMNS = list(dict.fromkeys(c for k in W for c in W[k]+[X[k],T[k],OK[k]]))


def crossings(prices,width):
    if not width>0. or not np.isfinite(width):
        raise ValueError('width')
    points = []
    j = 0
    for i in range(1,len(prices)):
        move = log(prices[i]/prices[j])
        if abs(move)>=width:
            points.append((i-j,1 if move>0 else -1,1.-width/abs(move)))
            j = i
    return points


def composition(n,s):
    return (n-1)*(s-n)/(s*(n+1))


def observed(prices,width):
    points = crossings(prices,width)
    n = len(points)
    if n<2:
        return {}
    l,z,o = zip(*points)
    s = sum(l)
    a = [log1p(t) for t in l]
    mean = fsum(a)/n
    size = fsum(o)/n
    def cov(turn):
        if min(a)==max(a) or min(o)==max(o):
            return 0.
        return fsum((v-mean)*(o[(i+turn)%n]-size) for i,v in enumerate(a))/n
    d = dict(width_log=log(width),slots=len(prices)-1,exits=n,censor=len(prices)-1-s,
             end_move=abs(log(prices[-1]/prices[0])),mean_excess=size,
             wait_mean=mean,wait_second=fsum(x*x for x in a)/n,
             excess_second=fsum(x*x for x in o)/n)
    d.update({X[5]:n*sum(t*t for t in l)/s**2-1,T[5]:composition(n,s),
              X[63]:cov(0),T[63]:cov(1),OK[5]:1,OK[63]:1})
    reverse = [u!=v for u,v in zip(z,z[1:])]
    m = sum(reverse)
    if 0<m<n-1:
        def diff(bits):
            plus = fsum(x for x,b in zip(a[1:],bits) if b)
            minus = fsum(x for x,b in zip(a[1:],bits) if not b)
            return plus/m-minus/(n-1-m)
        d.update(reversals=m/(n-1),later_mean=fsum(a[1:])/(n-1),
                 later_second=fsum(x*x for x in a[1:])/(n-1),exit_sign=sum(z)/n)
        d.update({X[22]:diff(reverse),T[22]:diff(reverse[1:]+reverse[:1]),OK[22]:1})
    return {k:round(v*1.e10)/1.e10 for k,v in d.items()}


def longest(bars):
    ts = bars.timestamp
    price = bars.close.to_numpy(float).tolist()
    if (ts.hasnans or not ts.is_monotonic_increasing or ts.duplicated().any()
            or not np.isfinite(price).all() or not bars.close.gt(0.).all()):
        raise ValueError('clock')
    dates = ts.dt.normalize()
    new = dates.ne(dates.shift()) | ts.diff().ne(pd.Timedelta(minutes=10))
    starts = np.flatnonzero(new)
    table = {}
    for d,l,h in zip(dates.iloc[starts].tolist(),starts,np.r_[starts[1:],len(ts)]):
        if h-l>len(table.get(d,())):
            table[d] = price[l:h]
    return table


def features(raw,bars):
    if raw.duplicated(KEY).any() or raw[KEY].isna().any().any():
        raise ValueError('keys')
    out = pd.DataFrame(0.,index=raw.index,columns=COLUMNS)
    for t,g in raw.groupby('ticker'):
        if not g.date.is_monotonic_increasing:
            raise ValueError('order')
        days = longest(bars[t])
        y = g.rv.to_numpy(float,copy=True)
        if not np.isfinite(y).all() or (y<0.).any():
            raise ValueError('RV')
        if len(y)<=22:
            continue
        if t=='IRAO':
            y[g.date.eq(BREAK).to_numpy()] = np.nan
        history = np.lib.stride_tricks.sliding_window_view(y[:-1],22)
        scale = np.median(history,axis=1)
        rows = []
        for d,median,value in zip(g.date.iloc[22:],scale,y[22:]):
            if not (median>0. and np.isfinite(value)):
                rows.append({})
            else:
                rows.append(observed(days.get(d,()),sqrt(median/22.)))
        out.loc[g.index[22:],:] = pd.DataFrame(rows,columns=COLUMNS).fillna(0.).to_numpy()
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError('features')
    return out

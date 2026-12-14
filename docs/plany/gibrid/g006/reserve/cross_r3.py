"""R3 fixed early experiment. All cross-horizon requests share one origin."""
from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
import numpy as np
import pandas as pd
from switch_r2 import forecast as discrete

KEYS = ['ticker','date']
FORECASTS = ['F','G','f1','g1','f5','g5']
NEW = ['P00','P01','P10','P11','W0','W1','m0','m1']
REPEATS = ['D0','F','G']
FLAGS = ['upper','lower','either','change0','change1']


def join(raw):
    p = raw[22].loc[raw[22].rv.gt(0)].copy()
    for h in (1,5):
        a = raw[h][KEYS+['tp','F','G']].rename(columns={'tp':f'tp{h}','F':f'f{h}','G':f'g{h}'})
        p = p.merge(a,on=KEYS,how='left',validate='one_to_one')
    if not ((p.date<p.tp1)&(p.tp1<p.tp5)&(p.tp5<p.tp)).all():
        raise ValueError('coverage or target order')
    return p.drop(columns=['tp1','tp5']).sort_values(KEYS).reset_index(drop=True)


def states(p):
    if (p.duplicated(KEYS).any() or p[KEYS].isna().any(axis=None)
            or not (np.isfinite(p[FORECASTS]) & p[FORECASTS].gt(0)).all(axis=None)):
        raise ValueError('incomplete forecasts')
    def direction(f,g,b,c):
        diff = Q(f)*Q(g)-Q(b)*Q(c)
        return (diff>0)-(diff<0)
    return list(zip(np.sign(p.F-p.G).astype(int),map(direction,p.f1,p.g1,p.f5,p.g5)))


def total(values):
    # Balanced exact rational summation.
    if len(values)<8:
        return sum(values,Q())
    mid = len(values)//2
    return total(values[:mid])+total(values[mid:])


def predictions(history,queries,tau):
    if queries.date.lt(tau).any() or not (history.date<history.tp).all():
        raise ValueError('time')
    t = history[(history.date<tau)&(history.tp<tau)].copy()
    if not (np.isfinite(t.rv)&t.rv.gt(0)).all():
        raise ValueError('maturity')
    queries = queries[KEYS+FORECASTS].reset_index(drop=True)
    signals = states(queries)
    groups = defaultdict(list)
    for (s,a),i,y,f in zip(states(t),t.ticker,t.rv,t.F):
        for state in [(s,),(s,a)]:
            z = Q(y)/Q(f)
            groups[state].append(z)
            groups[state,i].append(z)

    @lru_cache(None)
    def sums(key):
        return len(groups[key]),total(groups[key])

    @lru_cache(None)
    def mean(state,i,control=False):
        N,S = sums(state)
        n,r = sums((state,i))
        if control:
            M,A = sums(state[:1])
            k,b = sums((state[:1],i))
            S = A*N/M if N else Q()
            r = b*n/k if n else Q()
        U = (S+17)/(N+17)
        return N,n,(r+17*U)/(n+17)

    rename = dict(F='f',G='g')
    d = discrete(t.rename(columns=rename),queries.rename(columns=rename),tau)
    results = []
    for (s,a),row in zip(signals,queries.itertuples(index=False)):
        N0,n0,T0 = mean((s,),row.ticker)
        N1,n1,T1 = mean((s,a),row.ticker)
        _,_,Tstar = mean((s,a),row.ticker,True)
        l,u = sorted((row.F,row.G))
        lo,hi = min(row[2:]),max(row[2:])
        def changed(T):
            return (lo<l and T<Q(l)/Q(row.F)) or (hi>u and T>Q(u)/Q(row.F))
        m0,m1,mstar = [float(Q(row.F)*T) for T in (T0,T1,Tstar)]
        results.append(dict(s=s,a=a,N0=N0,n0=n0,N1=N1,n1=n1,m0=m0,m1=m1,mstar=mstar,
                            upper=hi>u,lower=lo<l,either=lo<l or hi>u,
                            change0=changed(T0),change1=changed(T1)))
    out = pd.concat([queries,pd.DataFrame(results)],axis=1).assign(u=d.ua,D0=d.wa)
    for j,fields in enumerate([['F','G'],FORECASTS]):
        low,high = out[fields].min(axis=1),out[fields].max(axis=1)
        for src,dst in [('m0','P0'),('m1','P1'),('mstar','W')]:
            out[dst+str(j)] = out[src].clip(lower=low,upper=high)
    if not (np.isfinite(out[NEW])&out[NEW].gt(0)).all(axis=None):
        raise ValueError('output')
    return out


def evaluate(p):
    rows = []
    for q in (2,3,4):
        tau = pd.Timestamp(2018,3*q-2,1)
        target = p.loc[p.date.dt.quarter.eq(q)].reset_index(drop=True)
        queries = target[KEYS+FORECASTS]
        r = predictions(p,queries,tau)
        truncated = p[p.tp<tau]
        altered = p.copy()
        altered.loc[p.tp>=tau,'rv'] = np.nan
        for other in [truncated,altered]:
            pd.testing.assert_frame_equal(r,predictions(other,queries,tau),check_exact=True)
        # Cut off all later inputs at the first forecast date of each quarter.
        first = queries.date.eq(queries.date.min())
        isolated = predictions(truncated,queries[first],tau)
        pd.testing.assert_frame_equal(isolated,r[first].reset_index(drop=True),check_exact=True)
        rows.append(r.assign(quarter=q,tp=target.tp,rv=target.rv))
    b = pd.concat(rows,ignore_index=True)
    if b.ticker.nunique()!=17 or not b.groupby('quarter').ticker.nunique().eq(17).all():
        raise ValueError('universe')
    return b.assign(weight=1/(17*b.groupby('ticker').rv.transform('size')),
                    quarter_weight=1/(17*b.groupby(['quarter','ticker']).rv.transform('size')))

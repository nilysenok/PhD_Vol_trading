"""One fixed level estimate and alternative caps in R4."""
from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from math import fsum
import numpy as np
import pandas as pd
from cross_r3 import total,KEYS,FORECASTS

NEW = ['D','U','T','W','S','R']
REPEATS = ['B','E','M0']
MASS = ['below','above','inside']
EXACT = ['s','N','n','Ni','down','up']+MASS
LOGS = ['d','u','dbar','ubar','v0','v1','a0','a1']
LEVELS = ['L0','U0','L1','U1']+NEW+REPEATS


def intervals(p):
    if (p.duplicated(KEYS).any() or p[KEYS].isna().any(axis=None)
            or not (np.isfinite(p[FORECASTS])&p[FORECASTS].gt(0)).all(axis=None)):
        raise ValueError('incomplete forecasts')
    l,u = p[['F','G']].min(axis=1),p[['F','G']].max(axis=1)
    lo,hi = p[FORECASTS].min(axis=1),p[FORECASTS].max(axis=1)
    d = np.log1p((l-lo)/lo)
    a = np.log1p((hi-u)/u)
    return p.assign(s=np.sign(p.F-p.G).astype(int),L0=l,U0=u,L1=lo,U1=hi,
                    d=d,u=a,down=lo<l,up=hi>u)


def fitted(t):
    z = defaultdict(list)
    widths = defaultdict(list)
    for row in t.itertuples(index=False):
        y = Q(row.rv)/Q(row.F)
        z[row.s].append(y)
        z[row.s,row.ticker].append(y)
        widths[row.ticker].append((row.d,row.u))
    market = (fsum(t.d)/len(t),fsum(t.u)/len(t)) if len(t) else (0.,0.)

    @lru_cache(None)
    def common(s):
        return (total(z[s])+17)/(len(z[s])+17)

    @lru_cache(None)
    def estimate(s,i):
        n = len(z[s,i])
        m = (total(z[s,i])+17*common(s))/(n+17)
        count = len(widths[i])
        d,u = [(fsum(v[j] for v in widths[i])+17*prior)/(count+17)
               for j,prior in enumerate(market)]
        return len(z[s]),n,count,m,d,u
    return estimate


def predict(history,request,tau):
    if (list(request.columns)!=KEYS+FORECASTS or request.date.lt(tau).any()
            or not (history.date<history.tp).all() or request.empty):
        raise ValueError('query or time')
    prefix = history.loc[(history.date<tau)&(history.tp<tau)]
    if not (np.isfinite(prefix.rv)&prefix.rv.gt(0)).all():
        raise ValueError('invalid mature targets')
    model = fitted(intervals(prefix))
    q = intervals(request.reset_index(drop=True))
    values = []
    for row in q.itertuples(index=False):
        N,n,Ni,scale,dbar,ubar = model(row.s,row.ticker)
        level = Q(row.F)*scale
        below,above = level<Q(row.L0),level>Q(row.U0)
        values.append(dict(N=N,n=n,Ni=Ni,M0=float(level),below=below,above=above,
                           inside=not (below or above),dbar=dbar,ubar=ubar))
    q = pd.concat([q,pd.DataFrame(values)],axis=1)
    v0,v1 = q.dbar+q.ubar,q.d+q.u
    a0 = q.dbar.div(v0.where(v0>0)).fillna(.5)
    b0 = q.ubar.div(v0.where(v0>0)).fillna(.5)
    a1 = q.d.div(v1.where(v1>0)).fillna(a0)
    b1 = q.u.div(v1.where(v1>0)).fillna(b0)
    def project(x,y):
        return q.M0.clip(lower=q.L0*np.exp(-x),upper=q.U0*np.exp(y))
    typical = project(q.dbar,q.ubar)
    q = q.assign(v0=v0,v1=v1,a0=a0,a1=a1,
        B=q.M0.clip(lower=q.L0,upper=q.U0),E=q.M0.clip(lower=q.L1,upper=q.U1),
        D=q.M0.clip(lower=q.L1,upper=q.U0),U=q.M0.clip(lower=q.L0,upper=q.U1),
        T=typical,W=project(v1*a0,v1*b0),
        S=project(v0*a1,v0*b1).where(v1>0,typical),R=project(q.u,q.d))
    if (not (np.isfinite(q[LEVELS])&q[LEVELS].gt(0)).all(axis=None)
            or not np.isfinite(q[LOGS]).all(axis=None) or not q[MASS].sum(axis=1).eq(1).all()):
        raise ValueError('numeric output')
    return q


def evaluate(p):
    result = []
    for k in (2,3,4):
        tau = pd.Timestamp(2018,3*k-2,1)
        targets = p[p.date.dt.quarter.eq(k)].reset_index(drop=True)
        queries = targets[KEYS+FORECASTS]
        r = predict(p,queries,tau)
        aged = p[p.tp<tau]
        altered = p.copy()
        altered.loc[p.tp>=tau,'rv'] = np.nan
        for other in (aged,altered):
            pd.testing.assert_frame_equal(r,predict(other,queries,tau),check_exact=True)
        first = queries.date.eq(queries.date.min())
        pd.testing.assert_frame_equal(r[first].reset_index(drop=True),
                                      predict(aged,queries[first],tau),check_exact=True)
        result.append(r.assign(quarter=k,tp=targets.tp,rv=targets.rv))
    b = pd.concat(result,ignore_index=True)
    if b.ticker.nunique()!=17 or not b.groupby('quarter').ticker.nunique().eq(17).all():
        raise ValueError('universe')
    return b.assign(weight=1/(17*b.groupby('ticker').rv.transform('size')),
                    quarter_weight=1/(17*b.groupby(['quarter','ticker']).rv.transform('size')))

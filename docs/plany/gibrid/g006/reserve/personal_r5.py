"""One-sided release and all 16 cyclic assignments on frozen prefixes."""
from fractions import Fraction as Q
from math import fsum
import numpy as np
import pandas as pd
from cross_r3 import KEYS,FORECASTS,total
from bounds_r4 import fitted,intervals

SHIFTS = [f'X{k}' for k in range(1,17)]
VARIANTS = ['B','D','T','A','ZG']+SHIFTS
MODELS = [f'{v}_{m}' for m in 'MC' for v in VARIANTS]
EXACT = ['N','n','Ni','Nall','s','Z']
LEVELS = ['L0','U0','L1','M','C']+MODELS
LOGS = ['d','a','t']


def assignments(names):
    ordered = sorted(names)
    if len(ordered)!=17 or len(set(ordered))!=17:
        raise ValueError('roster')
    return {i:[ordered[(ix+k)%17] for k in range(1,17)] for ix,i in enumerate(ordered)}


def predict(history,request,tau,names):
    if (list(request.columns)!=KEYS+FORECASTS or request.date.lt(tau).any()
            or not (history.date<history.tp).all() or request.empty):
        raise ValueError('query or time')
    roster = assignments(names)
    p = intervals(history.loc[(history.date<tau)&(history.tp<tau)])
    if not (np.isfinite(p.rv)&p.rv.gt(0)).all():
        raise ValueError('invalid mature targets')
    if not (p.ticker.isin(roster).all() and request.ticker.isin(roster).all()):
        raise ValueError('unknown name')
    model = fitted(p)
    common = (total([Q(y)/Q(f) for y,f in zip(p.rv,p.F)])+17)/(len(p)+17)
    typical = fsum(p.d)/len(p) if len(p) else 0.
    by_name = {i:model(0,i)[4] for i in roster}
    q = intervals(request.reset_index(drop=True))[KEYS+FORECASTS+['s','L0','U0','L1','d']]
    q = q.assign(Z=(q.f1<q.f5)&(q.f5<q.F)&(q.g1<q.g5)&(q.g5<q.G),Nall=len(p),a=typical)
    values = []
    for row in q.itertuples(index=False):
        N,n,Ni,scale,dbar,_ = model(row.s,row.ticker)
        values.append(dict(N=N,n=n,Ni=Ni,M=float(Q(row.F)*scale),C=float(Q(row.F)*common),t=dbar))
    q = pd.concat([q,pd.DataFrame(values)],axis=1)
    limits = dict(B=q.L0,D=q.L1,T=q.L0*np.exp(-q.t),A=q.L0*np.exp(-q.a))
    for k,key in enumerate(SHIFTS):
        shift = {i:by_name[peers[k]] for i,peers in roster.items()}
        limits[key] = q.L0*np.exp(-q.ticker.map(shift).astype(float))
    for m in 'MC':
        for v,low in limits.items():
            q[f'{v}_{m}'] = q[m].clip(lower=low,upper=q.U0)
        q[f'ZG_{m}'] = q[f'T_{m}'].where(q.Z,q[f'B_{m}'])
    if (not (np.isfinite(q[LEVELS])&q[LEVELS].gt(0)).all(axis=None)
            or not np.isfinite(q[LOGS]).all(axis=None)):
        raise ValueError('numeric output')
    return q


def evaluate(p,names):
    result = []
    for k in (2,3,4):
        tau = pd.Timestamp(2018,3*k-2,1)
        targets = p[p.date.dt.quarter.eq(k)].reset_index(drop=True)
        queries = targets[KEYS+FORECASTS]
        r = predict(p,queries,tau,names)
        aged = p[p.tp<tau]
        altered = p.copy()
        altered.loc[p.tp>=tau,'rv'] = np.nan
        for other in (aged,altered):
            pd.testing.assert_frame_equal(r,predict(other,queries,tau,names),check_exact=True)
        first = queries.date.eq(queries.date.min())
        pd.testing.assert_frame_equal(r[first].reset_index(drop=True),
                                      predict(aged,queries[first],tau,names),check_exact=True)
        result.append(r.assign(quarter=k,tp=targets.tp,rv=targets.rv))
    b = pd.concat(result,ignore_index=True)
    if set(b.ticker)!=set(names) or not b.groupby('quarter').ticker.nunique().eq(17).all():
        raise ValueError('universe')
    return b.assign(weight=1/(17*b.groupby('ticker').rv.transform('size')),
                    quarter_weight=1/(17*b.groupby(['quarter','ticker']).rv.transform('size')))

"""One fixed corridor and eight calibrations. Decimal arithmetic before clipping."""
from collections import defaultdict
from decimal import Decimal as D, localcontext
from fractions import Fraction
import numpy as np
import pandas as pd
from cross_r3 import KEYS,FORECASTS,total

NAMES = ['C','S','I','H','B0','BS','BI','BA']
RAW = ['raw_'+key for key in NAMES]
QUERY = KEYS+['F','G']
SIGNS = (-1,0,1)
PREC = 96
TOL = D('1e-75')
ZERO = D(0)
ONE = D(1)


def ipf(w,target):
    rows = range(len(w))
    cols = range(len(w[0]))
    def rsum(b,i):
        return sum(w[i][j]*b[i][j] for j in cols)
    def csum(b,j):
        return sum(w[i][j]*b[i][j] for i in rows)
    if not all(w[i][j]>0 and target[i][j]>0 for i in rows for j in cols):
        raise ValueError('IPF positivity')
    r = [rsum(target,i) for i in rows]
    c = [csum(target,j) for j in cols]
    b = [[ONE for j in cols] for i in rows]
    for cycle in range(1,10001):
        for i in rows:
            ratio = r[i]/rsum(b,i)
            for j in cols:
                b[i][j] *= ratio
        for j in cols:
            ratio = c[j]/csum(b,j)
            for i in rows:
                b[i][j] *= ratio
        er = max(abs(rsum(b,i)/r[i]-1) for i in rows)
        ec = max(abs(csum(b,j)/c[j]-1) for j in cols)
        if max(er,ec)<=TOL:
            return b,cycle,er,ec
    raise ValueError('IPF convergence')


def has_rectangle(count,i,s):
    return count[i,s]>0 and any(j!=i and u!=s and count[i,u]>0 and count[j,s]>0
                                 and count[j,u]>0 for j,u in count)


def check(p,fields):
    if (p.duplicated(KEYS).any() or p[KEYS].isna().any(axis=None)
            or not (np.isfinite(p[fields])&p[fields].gt(0)).all(axis=None)):
        raise ValueError('incomplete panel')


def fit(history,tau,roster):
    names = sorted(roster)
    if len(set(names))!=17 or len(names)!=17 or not history.date.lt(history.tp).all():
        raise ValueError('universe or target')
    p = history.loc[(history.date<tau)&(history.tp<tau)].sort_values(KEYS)
    check(p,FORECASTS+['rv'])
    if not p.ticker.isin(names).all():
        raise ValueError('unknown name')
    z = defaultdict(list)
    spread = ZERO
    for row in p.itertuples(index=False):
        s = int(row.F>row.G)-int(row.F<row.G)
        z[row.ticker,s].append(Fraction(row.rv)/Fraction(row.F))
        l = min(row.F,row.G)
        spread += (D(l)/D(min(l,row.f1,row.f5,row.g1,row.g5))).ln()
    a = spread/len(p) if len(p) else ZERO
    keys = [(i,s) for i in names for s in SIGNS]
    n = {k:len(z[k]) for k in keys}
    def ratio(key):
        x = total(z[key])
        return D(x.numerator)/D(x.denominator)
    r = {k:ratio(k) for k in keys}
    C = (sum(r.values())+17)/(len(p)+17)
    S = {s:(sum(r[i,s] for i in names)+17)/(sum(n[i,s] for i in names)+17) for s in SIGNS}
    I = {i:(sum(r[i,s] for s in SIGNS)+17*C)/(sum(n[i,s] for s in SIGNS)+17) for i in names}
    w = {k:n[k]+17 for k in keys}
    H = {(i,s):(r[i,s]+17*S[s])/w[i,s] for i,s in keys}
    def mean(group):
        return sum(w[k]*H[k] for k in group)/sum(w[k] for k in group)
    B0 = mean(keys)
    BS = {s:mean([(i,s) for i in names]) for s in SIGNS}
    BI = {i:mean([(i,s) for s in SIGNS]) for i in names}
    def matrix(d):
        return [[d[i,s] for s in SIGNS] for i in names]
    ba,cycles,er,ec = ipf(matrix(w),matrix(H))
    cells = {}
    for ix,i in enumerate(names):
        for j,s in enumerate(SIGNS):
            b = dict(C=C,S=S[s],I=I[i],H=H[i,s],B0=B0,BS=BS[s],BI=BI[i],BA=ba[ix][j])
            if not all(x.is_finite() and x>0 for x in b.values()):
                raise ValueError('nonpositive coefficient')
            cells[i,s] = dict(ticker=i,s=s,n_is=n[i,s],rectangle=has_rectangle(n,i,s),
                              w=w[i,s],a=a,**b)
    return cells,dict(cycles=cycles,row_error=er,column_error=ec)


def forecast(cells,queries,tau):
    if list(queries.columns)!=QUERY or queries.date.lt(tau).any() or queries.empty:
        raise ValueError('queries')
    check(queries,['F','G'])
    result = []
    for row in queries.itertuples(index=False):
        f,g = D(row.F),D(row.G)
        s = int(f>g)-int(f<g)
        cell = cells[row.ticker,s]
        lo,hi = min(f,g)*(-cell['a']).exp(),max(f,g)
        out = dict(ticker=row.ticker,date=row.date,F=row.F,G=row.G,s=s,n_is=cell['n_is'],
                   rectangle=cell['rectangle'],a=cell['a'],lower=lo,upper=hi)
        for key in NAMES:
            raw = f*cell[key]
            out['raw_'+key] = raw
            out[key] = max(lo,min(hi,raw))
        result.append(out)
    return pd.DataFrame(result)


def predict(history,queries,tau,roster):
    with localcontext() as ctx:
        ctx.prec = PREC
        cells,stats = fit(history,tau,roster)
        return forecast(cells,queries,tau),cells,stats

"""DM_480: hypothetical allocations of a loss budget. No forecast output."""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import norm
from . import znach,metr,chtenie
from .round_report import ROOT,save
from .krug159_161 import source

Z = norm.isf(.005)


def curves(a,b,h,goal):
    dm = znach.dm(a-b,h)
    n = len(a)
    A,B = a.sum(),b.sum()
    if not (A>goal>0 and B>0):
        raise ValueError('Loss budget')
    def variance(x):
        return znach.dm(x,h)['lrv']
    v0,v2 = variance(a),variance(b)
    v1 = dm['lrv']-v0-v2
    coef = np.array([A*A,-2*A*B,B*B])/n-Z**2*np.array([v0,v1,v2])
    roots = sorted(float(z.real) for z in np.roots(coef[::-1]) if abs(z.imag)<1.e-12)
    limit = min(1.,goal/B)
    knots = [0.]+[r for r in roots if 0<r<limit]+[limit]
    def passes(t):
        result = znach.dm(a-t*b,h)
        return result['lrv']>0 and result['dm']>Z
    intervals = []
    for left,right in zip(knots,knots[1:]):
        mid = (left+right)/2
        ok = passes(mid)
        assert ok==(np.polynomial.polynomial.polyval(mid,coef)>0)
        if ok:
            l = '[' if left==0 and passes(left) else '('
            r = ']' if right==limit and passes(right) else ')'
            intervals.append(f'{l}{left:.12g},{right:.12g}{r}')
    for t in knots:
        result = znach.dm(a-t*b,h)
        np.testing.assert_allclose(result['lrv'],v0+t*(v1+t*v2),rtol=1.e-11,atol=1.e-18)
        if t in roots:
            np.testing.assert_allclose(result['dm'],Z,atol=1.e-10,rtol=0.)
    lo,hi = 0.,float(a.max())
    for _ in range(80):
        m = (lo+hi)*.5
        if np.minimum(a,m).sum()<A-goal:
            lo = m
        else:
            hi = m
    d = np.minimum(a,hi)
    np.testing.assert_allclose((a-d).sum(),goal,atol=1.e-13,rtol=0.)
    other = znach.dm(d,h)
    return dict(h=h,A=A,Q=B,G=goal,dm=dm['dm'],lrv=dm['lrv'],
                ratio=dm['lrv']/(n*(dm['mean_d']/Z)**2),
                roots=str(roots),limit=limit,intervals=' '.join(intervals) or 'empty',
                cap=hi,cap_dm=other['dm'],cap_p=other['p2'])


def calculate(h,goal):
    p = source('full',h)
    _,t = chtenie.zagruzit('harj','full',h)
    q = p.merge(t[['ticker','date','loss']],on=['ticker','date'],validate='one_to_one')
    if len(q)!=len(p) or q.ticker.nunique()!=17:
        raise ValueError('Keys')
    w = 1/(17*q.groupby('ticker').date.transform('size'))
    daily = pd.DataFrame(dict(a=q.loss*w,b=metr.qlike(q.H152_P22,q.rv)*w)).groupby(q.date).sum()
    row = curves(daily.a.to_numpy(),daily.b.to_numpy(),h,goal)
    ref = pd.read_csv(ROOT/'krug_152/DM_BENCHMARKS.csv')
    g = ref.query('benchmark=="harj" and period=="full" and pravilo=="H152_P22"')
    np.testing.assert_allclose(row['dm'],g.loc[g.h.eq(h),'dm'].item(),rtol=1.e-12)
    return row


if __name__=='__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--check',action='store_true')
    rows = pd.DataFrame([calculate(h,g) for h,g in zip((1,5,22),(.292,.469,.678))])
    dest = ROOT/'review_480'
    dest.mkdir(exist_ok=True)
    save(dest/'DM.csv',rows.to_csv(index=False),args.parse_args().check)

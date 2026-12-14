"""K560. Is the uncertainty about the forecast session economically relevant?"""
from functools import lru_cache
import sys
import numpy as np
import pandas as pd

from . import month557 as clock
from .month557 import prepare, FEATURES, BASE, TIME
from .krug555_557 import design, mem, K, ROOT, day, order, NAMES
from .response556 import optimum

EXTRA = ('unbounded.csv','calendar.csv','mechanism.csv','COEF.csv')


def support(g,h):
    return np.isfinite(g[BASE+[f'{col}_{h}' for col in TIME]].to_numpy()).all(1)&g.B.gt(0.).to_numpy()


def inputs(g,h):
    w = np.column_stack((np.log(g.B),g[BASE],g[[f'{col}_{h}' for col in TIME]]))
    q,q0,z,z0,p,p0 = g[[f'{col}_{h}' for col in clock.SIGNAL[:-1]]].to_numpy().T
    x = g.abs_drift.to_numpy()
    v = np.column_stack((w,q,q0,q0*x))
    reduced = np.column_stack((v,p-q,p0-q0))
    return (w,v[:,:-1],v[:,:-2],np.column_stack((w,z)),v,np.column_stack((w,q,q0,z0*x)),
            np.column_stack((reduced,(p0-q0)*x)),reduced)


def layout(w,fit=None):
    if fit is not None:
        return design(w[:,fit[0]],fit[1])[0]
    keep = []
    for j in range(w.shape[1]):
        if np.ptp(w[:,j]) and not any(np.array_equal(w[:,k],w[:,j]) for k in keep):
            keep.append(j)
    x,stats = design(w[:,keep])
    return x,(keep,stats)


def estimate(g,h):
    valid = g.loc[support(g,h)]
    n = len(valid)
    if n<22:
        return n,None
    ratio = (valid.y/valid.B).to_numpy()
    results = []
    for w in inputs(valid,h):
        x,fit = layout(w)
        b,pg = optimum(x,ratio)
        all_b = np.zeros(w.shape[1]+1)
        all_b[[0,*[1+k for k in fit[0]]]] = b
        results.append((fit,b,pg,all_b))
    return n,results


def fit(data,cut):
    stat,result = day.fit(data,cut),{}
    for (h,t),g in mem.mature(data,cut).groupby(['h','ticker']):
        p,width,_ = order.controls(g,h,stat[h].loc[t,22])
        result[h,t] = p,width,estimate(g,h)
    return stat,result


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def predicted(g,h,params):
    ratios = [np.exp(order.product(layout(w,f),b)) for w,(f,b,_,_) in zip(inputs(g,h),params)]
    out = np.column_stack(ratios)*g.B.to_numpy()[:,None]
    if not (np.isfinite(out)&(out>0.)).all():
        raise ValueError('invalid forecasts')
    return out


def adjust(q,h,model):
    stat,result = model
    out = mem.frame(q)
    for k in K:
        out[f'u{k}'] = np.nan
    rows = []
    for t,g in q.groupby('ticker'):
        d,(n,params) = mem.fallback(g,h,t,stat,result,(0,None))
        out.loc[g.index] = np.repeat(d[:,None],len(out.columns),axis=1)
        ix = g.index[support(g,h)] if params is not None else g.index[:0]
        if len(ix):
            v = predicted(g.loc[ix],h,params)
            out.loc[ix,'v0'] = v[:,1]
        pg = max(u for _,_,u,_ in params) if params is not None else 0.
        for j,k in enumerate(K):
            changed = 0
            if len(ix):
                out.loc[ix,f'd{k}'] = v[:,0]
                out.loc[ix,[k,f'u{k}']] = v[:,2+2*j:4+2*j]
                changed = np.count_nonzero(np.abs(np.log(v[:,2+2*j]/v[:,0]))>1.e-12)
            rows.append(dict(h=h,ticker=t,k=k,n=n,available=len(ix),changed=int(changed),pg=pg))
    return out,rows


def parameters(end,cut):
    rows = []
    for (h,t),(_,_,(n,params)) in trained(end,cut)[1].items():
        for j,name in enumerate(NAMES):
            row = dict(cut=str(cut.date()),h=h,ticker=t,model=name,n=n)
            if params is not None:
                _,_,pg,beta = params[j]
                row.update(pg=pg,**{f'b{i}':v for i,v in enumerate(beta)})
            rows.append(row)
    if len(rows)!=408:
        raise ValueError('training coverage')
    return rows


def coefficients(all_cuts):
    periods = [('2016-12-31','2015Q1','2016Q1'),('2018-12-31','2015Q1','2018Q1')]
    if all_cuts:
        periods += [('2025-12-31','2017Q2','2025Q4'),('2026-02-03','2017Q2','2026Q1')]
    unique = {}
    for end,start,stop in periods:
        for period in pd.period_range(start,stop,freq='Q'):
            cut = period.start_time
            rows = parameters(end,cut)
            if cut in unique and rows != unique[cut]:
                raise ValueError(('prefix mismatch',cut))
            unique[cut] = rows
    columns = ['cut','h','ticker','model','n','pg',*[f'b{i}' for i in range(33)]]
    table = pd.DataFrame([r for cut in sorted(unique) for r in unique[cut]],columns=columns)
    if all_cuts and table.iloc[:5304].to_csv(index=False)!=(ROOT/'early_557/COEF.csv').read_text():
        raise ValueError('early coefficients')
    return table


if __name__ == '__main__':
    from .round_batch import guard
    from .krug555_557 import preflight
    check = '--check' in sys.argv
    if '--all-cuts' in sys.argv:
        day.save(ROOT/'deep_557/COEF.csv',coefficients(True).to_csv(index=False),check)
    else:
        guard(555,check,557)
        preflight()
        day.early(557,sys.modules[__name__],check)
        early = ROOT/'early_557'
        tables = []
        for b in ('full','T2019'):
            year = day.VAL[b]
            x,_,days = prepare(f'{year}-12-31')
            tables.append(clock.checks(x,days,b,year))
        for name,(a,b) in zip(['calendar','mechanism'],zip(*tables)):
            day.save(early/f'{name}.csv',pd.DataFrame(a+b).to_csv(index=False),check)
        day.save(early/'COEF.csv',coefficients(False).to_csv(index=False),check)
        prev = pd.read_csv(ROOT/'early_549/validation.csv',float_precision='round_trip')
        got = pd.read_csv(early/'validation.csv',float_precision='round_trip')
        np.testing.assert_array_equal(prev.control,got.control)

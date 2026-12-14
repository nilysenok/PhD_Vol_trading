"""K558. Conditional ratios with personal synchronisation and response direction."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd

from . import krug549_551 as mem
from .krug549_551 import K, ROOT, day, order, warmup, execute
from .pair555 import FEATURES, FIELDS, prepare
from .risk554 import design

EXTRA = ('unbounded.csv','pair.csv','COEF.csv')
NAMES = ('U','J','P5','V5','P22','V22','P63','V63')


def preflight():
    from .krug552_554 import preflight as previous
    previous()
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_pair555.py',
                    'tests/gl3v_gibrid/test_response556.py',
                    'tests/gl3v_gibrid/test_rebalance557.py'],check=True)


def support(g):
    return np.isfinite(g[FIELDS].to_numpy()).all(1) & g.B.gt(0).to_numpy()


def inputs(g):
    b = g.B.to_numpy()
    a,p,n,h,l,v,u = g[FIELDS[15:]].to_numpy().T
    w = np.column_stack((np.log(b),np.log(g.eq_energy/b),np.log(g.rvi_pos),
                         np.log(g.rvi_neg),g[FIELDS[3:15]]))
    return (w, *(np.column_stack((w,z)) for z in (n,a,p)),
            *(np.column_stack((w,a,z)) for z in (h,l,v,u)))


def estimate(g):
    valid = g.loc[support(g)]
    n = len(valid)
    if n<22:
        return n,None
    ratio = (valid.y/valid.B).to_numpy()
    results = []
    for w in inputs(valid):
        x,fit = design(w)
        beta,pg = order.joint(x,ratio)
        if not (np.isfinite(beta).all() and np.isfinite(pg) and pg<=1.e-9):
            raise ArithmeticError('regression')
        results.append((fit,beta,pg))
    return n,results


def fit(data, cut):
    stat,result = day.fit(data,cut),{}
    for (h,t),g in mem.mature(data,cut).groupby(['h','ticker']):
        p,width,_ = order.controls(g,h,stat[h].loc[t,22])
        result[h,t] = p,width,estimate(g)
    return stat,result


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def predicted(g,params):
    ratios = [np.exp(order.product(design(w,f)[0],b))
              for w,(f,b,_) in zip(inputs(g),params)]
    out = np.column_stack(ratios)*g.B.to_numpy()[:,None]
    if not (np.isfinite(out)&(out>0)).all():
        raise ValueError('invalid forecasts')
    return out


def adjust(q,h,model,diagnostic=False):
    stat,result = model
    out = mem.frame(q)
    for k in K:
        out[f'u{k}'] = np.nan
    rows,trace = [],[]
    for t,g in q.groupby('ticker'):
        d,(n,params) = mem.fallback(g,h,t,stat,result,(0,None))
        out.loc[g.index] = np.repeat(d[:,None],len(out.columns),axis=1)
        ix = g.index[support(g)] if params is not None else g.index[:0]
        if len(ix):
            v = predicted(g.loc[ix],params)
            out.loc[ix,'v0'] = v[:,1]
        pg = max(u for _,_,u in params) if params is not None else 0.
        for j,k in enumerate(K):
            changed = 0
            if len(ix):
                out.loc[ix,f'd{k}'] = v[:,0]
                out.loc[ix,[k,f'u{k}']] = v[:,2+2*j:4+2*j]
                changed = np.count_nonzero(np.abs(np.log(v[:,2+2*j]/v[:,0]))>1.e-12)
            rows.append(dict(h=h,ticker=t,k=k,n=n,available=len(ix),changed=int(changed),pg=pg))
        if diagnostic:
            selected = g.loc[ix]
            trace.append(dict(h=h,ticker=t,n=len(g),grid=int(support(g).sum()),active=len(ix),
                              complete=int(selected.pair_share.eq(1.).sum()),
                              both=int(selected.down_share.between(0.,1.,inclusive='neither').sum()),
                              mean_slots=(50*selected.pair_share).mean()))
    return out, trace if diagnostic else rows


def diagnostics(branch):
    year = day.VAL[branch]
    end = f'{year}-12-31'
    cut = pd.Timestamp(year,1,1)
    model = trained(end,cut)
    z = prepare(end)[1]
    for h,g in z[(z.date>=cut)&(z.tp.dt.year==year)&(z.y>0)].groupby('h'):
        _, trace = adjust(g.drop(columns=['tp','y','intra','boundary']),h,model,True)
        for row in trace:
            yield dict(branch=branch,**row)


def parameters(end,cut):
    rows = []
    for (h,t),(_,_,(n,params)) in trained(end,cut)[1].items():
        for j,name in enumerate(NAMES):
            row = dict(cut=str(cut.date()),h=h,ticker=t,model=name,n=n)
            if params is not None:
                _,beta,pg = params[j]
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
    columns = ['cut','h','ticker','model','n','pg',*[f'b{i}' for i in range(19)]]
    table = pd.DataFrame([r for cut in sorted(unique) for r in unique[cut]],columns=columns)
    if all_cuts and table.iloc[:5304].to_csv(index=False)!=(ROOT/'early_555/COEF.csv').read_text():
        raise ValueError('early coefficients')
    return table


if __name__ == '__main__':
    from .round_batch import guard
    check = '--check' in sys.argv
    if '--all-cuts' in sys.argv:
        day.save(ROOT/'deep_555/COEF.csv',coefficients(True).to_csv(index=False),check)
    else:
        guard(555,check,555)
        preflight()
        day.early(555,sys.modules[__name__],check)
        early = ROOT/'early_555'
        rows = [r for b in ('full','T2019') for r in diagnostics(b)]
        day.save(early/'pair.csv',pd.DataFrame(rows).to_csv(index=False),check)
        day.save(early/'COEF.csv',coefficients(False).to_csv(index=False),check)
        prev = pd.read_csv(ROOT/'early_549/validation.csv',float_precision='round_trip')
        got = pd.read_csv(early/'validation.csv',float_precision='round_trip')
        np.testing.assert_array_equal(prev.control,got.control)

"""K557. Causal intraday order predictors of the level and the two RV components."""
import sys
import numpy as np
import pandas as pd
from functools import lru_cache
from .lead554 import prepare, FEATURES, FIELDS
from . import krug549_551 as mem
from .krug549_551 import K, ROOT, day, order

EXTRA = ('unbounded.csv','lead.csv','COEF.csv')
NAMES = ('U','J','P5','V5','P22','V22','O63','I63','VO63','VI63')
DESIGN = (0,1,2,3,4,5,4,4,5,5)
O, I = (6,8), (7,9)


def support(g):
    return np.isfinite(g[FIELDS].to_numpy()).all(1) & g.B.gt(0).to_numpy()


def inputs(g):
    b = g.B.to_numpy()
    a, m, n, p = g[FIELDS[11:]].to_numpy().T
    w = np.column_stack((np.log(b),np.log(g.eq_energy/b),np.log(g.peer_energy/b),
                         np.log(g.rvi_pos),np.log(g.rvi_neg),g[FIELDS[4:11]]))
    return (w,np.column_stack((w,m)),np.column_stack((w,a)),np.column_stack((w,p)),
            np.column_stack((w,m,a-m)),np.column_stack((w,m,n-m)))


def design(w, fit=None):
    if fit is None:
        stats = order.stats(w)
        fit = stats, order.transform(w,stats).mean(0)
    stats, center = fit
    return np.column_stack((np.ones(len(w)),order.transform(w,stats)-center)),fit


def estimate(g):
    valid = g.loc[support(g)]
    n = len(valid)
    if n < 22:
        return n, None
    b = valid.B.to_numpy()
    y, o, i = valid[['y','boundary','intra']].to_numpy().T/b
    c = (1 + o.sum())/(2 + y.sum())
    if not 0 < c < 1 or not np.allclose(o+i,y,rtol=1.e-10,atol=1.e-14):
        raise ValueError('component targets')
    xs, fits = zip(*(design(w) for w in inputs(valid)))
    results = []
    for j, k in enumerate(DESIGN):
        r = o/c if j in O else i/(1-c) if j in I else y
        beta, pg = order.joint(xs[k], r)
        if not (np.isfinite(beta).all() and np.isfinite(pg) and pg<=1.e-9):
            raise ArithmeticError('regression')
        results.append((beta,pg))
    return n,(fits,c,results)


def fit(data, cut):
    stat,result = day.fit(data,cut),{}
    for (h,t),g in mem.mature(data,cut).groupby(['h','ticker']):
        p,width,_ = order.controls(g,h,stat[h].loc[t,22])
        result[h,t] = p,width,estimate(g)
    return stat,result


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def predicted(g, params):
    fits,c,results = params
    xs = [design(w,f)[0] for w,f in zip(inputs(g),fits)]
    r = np.column_stack([np.exp(order.product(xs[k],b)) for k,(b,_) in zip(DESIGN,results)])
    out = np.column_stack((r[:,:6],c*r[:,6]+(1-c)*r[:,7],c*r[:,8]+(1-c)*r[:,9]))
    out *= g.B.to_numpy()[:,None]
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
        pg = max(u for _,u in params[-1]) if params is not None else 0.
        for j,k in enumerate(K):
            changed = 0
            if len(ix):
                out.loc[ix,f'd{k}'] = v[:,0]
                out.loc[ix,[k,f'u{k}']] = v[:,2+2*j:4+2*j]
                changed = np.count_nonzero(np.abs(np.log(v[:,2+2*j]/v[:,0]))>1.e-12)
            rows.append(dict(h=h,ticker=t,k=k,n=n,available=len(ix),changed=int(changed),pg=pg))
        if params is not None and diagnostic:
            trace.append((g.loc[ix,'lead'].to_numpy(),params[-1][6][0][-1],params[-1][7][0][-1]))
    return out, trace if diagnostic else rows


def diagnostics(branch):
    year = day.VAL[branch]
    end = f'{year}-12-31'
    cut = pd.Timestamp(year,1,1)
    model = trained(end,cut)
    z = prepare(end)[1]
    for h,g in z[(z.date>=cut)&(z.tp.dt.year==year)&(z.y>0)].groupby('h'):
        _, trace = adjust(g.drop(columns=['tp','y','intra','boundary']),h,model,True)
        a = np.concatenate([t[0] for t in trace]) if trace else np.array([])
        def avg(j):
            return np.mean([t[j] for t in trace]) if trace else np.nan
        yield dict(branch=branch,h=h,n=len(g),available=len(a),up=int((a>1.e-12).sum()),
                   down=int((a< -1.e-12).sum()),open_beta=avg(1),intra_beta=avg(2))


def parameters(end,cut):
    rows = []
    for (h,t),(_,_,(n,params)) in trained(end,cut)[1].items():
        for j,name in enumerate(NAMES):
            row = dict(cut=str(cut.date()),h=h,ticker=t,model=name,n=n)
            if params is not None:
                beta,pg = params[-1][j]
                row.update(c=params[1],pg=pg,**{f'b{i}':v for i,v in enumerate(beta)})
            rows.append(row)
    if len(rows)!=510:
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
    columns = ['cut','h','ticker','model','n','c','pg',*[f'b{i}' for i in range(15)]]
    table = pd.DataFrame([r for cut in sorted(unique) for r in unique[cut]],columns=columns)
    if all_cuts and table.iloc[:6630].to_csv(index=False)!=(ROOT/'early_554/COEF.csv').read_text():
        raise ValueError('early coefficients')
    return table


if __name__ == '__main__':
    from .round_batch import guard
    from .krug552_554 import preflight
    check = '--check' in sys.argv
    if '--all-cuts' in sys.argv:
        day.save(ROOT/'deep_554/COEF.csv',coefficients(True).to_csv(index=False),check)
    else:
        guard(552,check,554)
        preflight()
        day.early(554,sys.modules[__name__],check)
        early = ROOT/'early_554'
        rows = [r for b in ('full','T2019') for r in diagnostics(b)]
        day.save(early/'lead.csv',pd.DataFrame(rows).to_csv(index=False),check)
        day.save(early/'COEF.csv',coefficients(False).to_csv(index=False),check)
        prev = pd.read_csv(ROOT/'early_549/validation.csv',float_precision='round_trip')
        got = pd.read_csv(early/'validation.csv',float_precision='round_trip')
        np.testing.assert_array_equal(prev.control,got.control)

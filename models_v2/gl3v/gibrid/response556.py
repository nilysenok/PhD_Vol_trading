"""K559. Joint conditional mean on observed signals with a slope prior."""
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from .stable556 import prepare, FIELDS, FEATURES, OTHER, transfer
from .krug555_557 import design, mem, K, ROOT, day, order, NAMES

EXTRA = ('unbounded.csv','stability.csv','COEF.csv')


def optimum(x,r,m=0.):
    if not (np.isfinite(x).all() and np.isfinite(r).all() and (r>=0).all() and abs(m)<=1.):
        raise ValueError('invalid QLIKE arguments')
    center = np.zeros(x.shape[1])
    center[-1] = m
    b = center.copy()
    eye = 22*np.eye(len(b))
    for _ in range(120):
        level = r*np.exp(-order.product(x,b))
        g = np.einsum('ij,i->j',x,1-level)+22*(b-center)
        pg = order.residual(b,g)
        if pg<=1.e-11:
            break
        h = np.dot(x.T,x*level[:,None])+eye
        if not np.isfinite(h).all():
            raise ArithmeticError('Hessian')
        free = ~(((b==1.)&(g<0))|((b==-1.)&(g>0)))
        d = np.zeros_like(b)
        while free.any():
            d[free] = np.linalg.solve(h[np.ix_(free,free)],-g[free])
            leaving = free&(((b==1.)&(d>0))|((b==-1.)&(d<0)))
            if not leaving.any():
                break
            free[leaving] = False
            d[leaving] = 0.
        for proposal in (d,-g/np.linalg.norm(h,ord=np.inf)):
            step = 1.
            for _ in range(45):
                trial = np.clip(b+step*proposal,-1.,1.)
                delta = trial-b
                slope = delta@g
                if slope<0 and order.change(x,level,b-center,delta)<=.0001*slope:
                    break
                step *= .5
            else:
                continue
            b = trial
            break
        else:
            break
    g = np.einsum('ij,i->j',x,1-r*np.exp(-order.product(x,b)))+22*(b-center)
    pg = order.residual(b,g)
    if not pg<=1.e-9:
        raise ArithmeticError(('K559 optimum',pg))
    return b,pg


def support(g):
    return np.isfinite(g[FIELDS].to_numpy()).all(1)&g.B.gt(0.).to_numpy()


def inputs(g,fit=None):
    b = g.B.to_numpy()
    a = g.lead.to_numpy()
    x = a*g.reliable.to_numpy()
    w = np.column_stack((np.log(b),np.log(g.eq_energy/b),np.log(g.rvi_pos),np.log(g.rvi_neg),
                         g[FIELDS[3:15]],g[['reliable','blocks','zz','has_r']+OTHER]))
    u,stats = design(w,None if fit is None else fit[0])
    c = fit[1] if fit is not None else (np.sqrt((x*x).sum()/(a*a).sum()) if a.any() else 0.)
    personal = np.column_stack((u,x))
    return (u,np.column_stack((u,a)),personal,np.column_stack((u,c*a)),
            np.column_stack((personal,g.peer_x)),np.column_stack((personal,g.peer_a)),
            personal,personal),(stats,c)


def fit(data,cut):
    stat,result = day.fit(data,cut),{}
    groups = mem.mature(data,cut).sort_values(['h','ticker','date'])
    for h,part in groups.groupby('h'):
        indices,slopes,local = {},{},{}
        for t,g in part.groupby('ticker'):
            p,width,_ = order.controls(g,h,stat[h].loc[t,22])
            v = g.loc[support(g)]
            n = len(v)
            if n<22:
                result[h,t] = p,width,(n,None)
                continue
            d = v.profile_date
            if not (d<v.date).all() or d.duplicated().any():
                raise ValueError('profile calendar')
            indices[t] = data[2][0].get_indexer(d)
            if (indices[t]<0).any():
                raise ValueError('missing profile')
            xs,f = inputs(v)
            ratio = (v.y/v.B).to_numpy()
            fits = [optimum(x,ratio) for x in xs[:6]]
            if np.square(xs[2][:,-1]).sum()>0:
                slopes[t] = fits[2][0][-1]
            local[t] = p,width,xs[2],ratio,f,fits
        for t,(p,width,x,y,f,fits) in local.items():
            meta = transfer(t,slopes,indices,data[2])
            cache = {0.:fits[2]}
            for key in ('m63','v63'):
                m = meta[key]
                if m not in cache:
                    cache[m] = optimum(x,y,m)
                fits.append(cache[m])
            result[h,t] = p,width,(len(y),(f,fits,meta))
    return stat,result


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def predicted(g,params):
    f,fits,_ = params
    xs,_ = inputs(g,f)
    out = np.column_stack([np.exp(order.product(x,b)) for x,(b,_) in zip(xs,fits)])
    out *= g.B.to_numpy()[:,None]
    if not (np.isfinite(out)&(out>0.)).all():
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
        pg = max(u for _,u in params[1]) if params is not None else 0.
        for j,k in enumerate(K):
            changed = 0
            if len(ix):
                out.loc[ix,f'd{k}'] = v[:,0]
                out.loc[ix,[k,f'u{k}']] = v[:,2+2*j:4+2*j]
                changed = np.count_nonzero(np.abs(np.log(v[:,2+2*j]/v[:,0]))>1.e-12)
            rows.append(dict(h=h,ticker=t,k=k,n=n,available=len(ix),changed=int(changed),pg=pg))
        if diagnostic:
            selected = g.loc[ix]
            meta = params[2] if params else dict(close=0,donors=0,m63=np.nan,v63=np.nan,max_shift=np.nan)
            trace.append(dict(h=h,ticker=t,n=len(g),active=len(ix),zero=int(selected.reliable.eq(0.).sum()),
                              mean_r=selected.reliable.mean(),mean_blocks=selected.blocks.mean(),
                              mean_peers=16*selected.peer_pct.mean(),**meta))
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
                beta,pg = params[1][j]
                row['c'] = params[0][1]
                row['m'] = params[2].get(name.lower() if name!='P63' else 'm63',0.)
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
    columns = ['cut','h','ticker','model','n','pg','m','c',*[f'b{i}' for i in range(42)]]
    table = pd.DataFrame([r for cut in sorted(unique) for r in unique[cut]],columns=columns)
    if all_cuts and table.iloc[:5304].to_csv(index=False)!=(ROOT/'early_556/COEF.csv').read_text():
        raise ValueError('early coefficients')
    return table


if __name__ == '__main__':
    from .round_batch import guard
    from .krug555_557 import preflight
    check = '--check' in sys.argv
    if '--all-cuts' in sys.argv:
        day.save(ROOT/'deep_556/COEF.csv',coefficients(True).to_csv(index=False),check)
    else:
        guard(555,check,556)
        preflight()
        day.early(556,sys.modules[__name__],check)
        early = ROOT/'early_556'
        rows = [r for b in ('full','T2019') for r in diagnostics(b)]
        day.save(early/'stability.csv',pd.DataFrame(rows).to_csv(index=False),check)
        day.save(early/'COEF.csv',coefficients(False).to_csv(index=False),check)
        prev = pd.read_csv(ROOT/'early_549/validation.csv',float_precision='round_trip')
        got = pd.read_csv(early/'validation.csv',float_precision='round_trip')
        np.testing.assert_array_equal(prev.control,got.control)

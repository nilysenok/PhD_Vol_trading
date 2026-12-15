"""K562. Horizon-specific probability of a positive bipower residual."""
from functools import lru_cache
from math import fsum
import sys
import numpy as np
import pandas as pd

from . import event559 as event
from .event559 import prepare,FEATURES,mem
from .krug558_560 import K, ROOT, day, order, START


EXTRA = ('unbounded.csv','run.csv','probability.csv','bins.csv','COEF.csv')


def columns(k,label):
    control = event.BASE+event.EXTRA[k]
    return control+([] if label=='V' else ['length' if label=='L' else event.X[k]])


def normalize(a,params=None):
    if not np.isfinite(a).all():
        raise ValueError('incomplete regressor')
    if params is None:
        mean,sd = np.mean(a,axis=0),np.std(a,axis=0)
        fixed = np.ptp(a,axis=0)==0.
        if (sd[~fixed]<=0.).any():
            raise ValueError('zero sd')
        sd[fixed] = 1.
    else:
        mean,sd,fixed,center = params
    z = np.tanh((a-mean)/sd)
    z[:,fixed] = 0.
    if params is None:
        center = z.mean(axis=0)
    return z-center,(mean,sd,fixed,center)


def solve(x,target):
    z,pars = normalize(x)
    lhs = np.einsum('ij,ik->jk',z,z)+22.*np.eye(z.shape[1])
    rhs = np.einsum('ij,i->j',z,target)
    beta = np.linalg.solve(lhs,rhs)
    resid = np.max(np.abs(lhs@beta-rhs))
    if not resid<=1.e-9*max(1.,np.max(np.abs(rhs))):
        raise ArithmeticError('normal equation error')
    return pars,beta,resid


def estimate(block):
    g = block[block.date.ge(START)].sort_values('date')
    n = len(g)
    if n<22:
        return n,None
    b,y,j = g[['B','y','jump']].to_numpy().T
    if not ((j>=0)&(j<=y)&(b>0)).all():
        raise ValueError('target')
    cont,excess = (y-j)/b,j/b
    r = cont+excess
    indicator = (j>0.).astype(float)
    share = fsum(cont)/fsum(r) if fsum(r)>0. else .5
    c = (fsum(cont)+22*share)/(n+22)
    d = (fsum(excess)+22*(1.-share))/(n+22)
    q = (indicator.sum()+1.)/(n+2.)
    fits = {}
    if 0.<indicator.sum()<n and c>0.:
        for k in K:
            for label in ('P','T','V','L') if k==22 else ('P','T','V'):
                target = r-(c+d) if label=='T' else indicator-q
                fits[k,label] = solve(g[columns(k,label)].to_numpy(),target)
    return n,(c,d,q,fits)


def fit(data,cut):
    if cut<=START:
        raise ValueError('cut')
    stat,result = day.fit(data,cut),{}
    for (h,t),block in mem.mature(data,cut).groupby(['h','ticker']):
        p,width,_ = order.controls(block,h,stat[h].loc[t,22])
        result[h,t] = p,width,estimate(block)
    return stat,result


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def predict(g,state,k,label):
    c,d,q,fits = state
    params,beta,_ = fits[k,label]
    z = normalize(g[columns(k,label)].to_numpy(),params)[0]
    change = np.einsum('ij,j->i',z,beta)
    if label=='T':
        return g.B.to_numpy()*np.maximum(.01*(c+d),c+d+change),None,None
    unbounded = q+change
    p = np.clip(unbounded,0.,1.)
    return g.B.to_numpy()*(c+d*(p/q)),p,unbounded


def adjust(q,h,model,extra=False):
    stat,result = model
    out = mem.frame(q)
    for k in K:
        out[f'u{k}'] = np.nan
    out['run'] = np.nan
    details,prob,bins = [],[],[]
    for t,g in q.groupby('ticker'):
        fallback,(n,state) = mem.fallback(g,h,t,stat,result,(0,None))
        out.loc[g.index] = np.repeat(fallback[:,None],len(out.columns),axis=1)
        ix = g.index[g.B.notna()&g.date.ge(START)] if state is not None else g.index[:0]
        if len(ix):
            c,d,rate,fits = state
            level = g.loc[ix,'B'].to_numpy()*(c+d)
            out.loc[ix,out.columns[1:]] = np.repeat(level[:,None],len(out.columns)-1,axis=1)
        active = g.loc[ix] if len(ix) and fits else g.iloc[:0]
        for k in K:
            info = dict(h=h,ticker=t,k=k,n=n,available=len(active),changed=0)
            if len(active):
                f,p,u = predict(active,state,k,'P')
                v,pv,_ = predict(active,state,k,'V')
                direct = predict(active,state,k,'T')[0]
                out.loc[ix,[k,f'd{k}',f'u{k}']] = np.column_stack((f,direct,v))
                if k==22:
                    out.loc[ix,'run'] = predict(active,state,k,'L')[0]
                info['changed'] = int((abs(np.log(f/level))>1.e-12).sum())
            details.append(info)
            if extra:
                row = dict(h=h,k=k,ticker=t,n=len(active),inactive=len(g)-len(active))
                if len(active):
                    a,r = evaluate(active,rate,p,pv,u,f,level)
                    row.update(a)
                    bins.extend(dict(h=h,k=k,**item) for item in r)
                prob.append(row)
    if not (out[q.B.notna()].gt(0)&np.isfinite(out[q.B.notna()])).all(axis=None):
        raise ValueError('incomplete predictions')
    return (out,details,prob,bins) if extra else (out,details)


def evaluate(g,q,p,pv,u,f,level):
    y,j,b = g[['y','jump','B']].to_numpy().T
    event = j>0.
    up = p>q
    false = up&~event
    use = false&(y>0)
    diff = y[use]*(1./f[use]-1./level[use])+np.log(f[use]/level[use])
    counts = dict(hits=int(event.sum()),p=p.mean(),q=q,
                  brier_p=np.mean((p-event)**2),brier_v=np.mean((pv-event)**2),
                  brier_q=np.mean((np.full(len(y),q)-event)**2),
                  clipped=int(((u<0.)|(u>1.)).sum()),raised=int(up.sum()),
                  false=int(false.sum()),false_n=int(use.sum()),false_loss=fsum(diff),
                  severity=np.mean(j[event]/b[event]) if event.any() else np.nan,
                  share=fsum(j/b)/fsum(y/b) if y.any() else np.nan)
    slots = np.searchsorted([.2,.4,.6,.8],p,side='right')
    return counts,[dict(bin=i,n=int((slots==i).sum()),sum_p=fsum(p[slots==i]),
                        hits=int(event[slots==i].sum())) for i in range(5)]


def parameters(end,cut):
    rows = []
    for (h,t),(_,_,(n,state)) in trained(end,cut)[1].items():
        for k in K:
            for label in ('P','T','V','L') if k==22 else ('P','T','V'):
                row = dict(cut=str(cut.date()),h=h,ticker=t,k=k,model=label,n=n,active=False)
                if state is not None:
                    c,d,q,fits = state
                    row.update(c=c,d=d,q=q,active=bool(fits))
                    if fits:
                        _,beta,residual = fits[k,label]
                        row.update(residual=residual,**{f'b{i}':b for i,b in enumerate(beta)})
                rows.append(row)
    if len(rows)!=510:
        raise ValueError('coverage')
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
            if unique.setdefault(cut,rows)!=rows:
                raise ValueError('prefix')
    cols = 'cut h ticker k model n c d q active residual'.split()+[f'b{i}' for i in range(13)]
    table = pd.DataFrame([r for cut in sorted(unique) for r in unique[cut]],columns=cols)
    if all_cuts and table.iloc[:6630].to_csv(index=False)!=(ROOT/'early_559/COEF.csv').read_text():
        raise ValueError('prefix mismatch')
    return table


def early(check):
    path = ROOT/'early_559'
    path.mkdir(exist_ok=True,parents=True)
    scores,detail,parts,runs,prob,bins = [],[],[],[],[],[]
    for b in ('full','T2019'):
        year = day.VAL[b]
        data = prepare(f'{year}-12-31')
        pairs = data[1]
        blocks = list(pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'))+[pd.Period(str(year),freq='Y')]
        for block in blocks:
            model = trained(f'{year}-12-31',block.start_time)
            sample = pairs[pairs.date.ge(block.start_time)&pairs.tp.le(block.end_time)]
            for h,g in sample.groupby('h'):
                z = g[g.y.gt(0)]
                v,rows = adjust(z,h,model)
                def loss(col):
                    ratio = z.y/v[col]
                    return (ratio-np.log(ratio)-1).groupby(z.ticker).mean().mean()
                base = (z.r-np.log(z.r)-1).groupby(z.ticker).mean().mean()
                for k in K:
                    value = loss(k)
                    scores.append(dict(branch=b,block=str(block),h=h,k=k,n=len(z),zeros=len(g)-len(z),
                         base=base,model=value,delta=value-base,names=z.ticker.nunique(),
                         control=loss(0),v0=loss('v0'),diagonal=loss(f'd{k}'),unbounded=loss(f'u{k}')))
                runs.append(dict(branch=b,block=str(block),h=h,k=22,loss=loss('run')))
                if block==blocks[-1]:
                    detail.extend(dict(branch=b,**row) for row in rows)
                    for rule,col in [('C',0),('I','v0'),*[(f'P{k}',k) for k in K]]:
                        parts.append(dict(branch=b,h=h,rule=rule,**day.decompose(z,v[col])))
                    _,_,a,r = adjust(g,h,model,True)
                    prob.extend(dict(branch=b,**row) for row in a)
                    bins.extend(dict(branch=b,**slot) for slot in r)
    val = pd.DataFrame(scores)
    ref = pd.read_csv(ROOT/'early_558/validation.csv',float_precision='round_trip')
    cols = ['branch','block','h','k','n','zeros','names','control','v0']
    pd.testing.assert_frame_equal(val[cols],ref[cols],check_exact=True)
    unbounded = val[['branch','block','h','k']].assign(loss=val.pop('unbounded'))
    idx = pd.MultiIndex.from_product([['full','T2019'],day.HS,K,range(5)],names=['branch','h','k','bin'])
    groups = pd.DataFrame(bins,columns=[*idx.names,'n','sum_p','hits'])
    totals = groups.groupby(list(idx.names)).sum().reindex(idx,fill_value=0).reset_index()
    for name,value in [('COEF',coefficients(False)),('validation',val),('diagnostics',detail),
                       ('unbounded',unbounded),('decomposition',parts),('run',runs),
                       ('probability',prob),('bins',totals)]:
        day.save(path/f'{name}.csv',pd.DataFrame(value).to_csv(index=False),check)


if __name__=='__main__':
    from .round_batch import guard
    from .krug558_560 import preflight
    check = '--check' in sys.argv
    if '--all-cuts' in sys.argv:
        day.save(ROOT/'deep_559/COEF.csv',coefficients(True).to_csv(index=False),check)
    else:
        guard(558,check,559)
        preflight()
        early(check)

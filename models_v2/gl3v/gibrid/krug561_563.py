"""K564. Reversal, retention, and synchronous moves. Direct horizon fits."""
from functools import lru_cache
from math import fsum
import sys
import subprocess
import numpy as np
import pandas as pd

from . import noise561 as noise
from .noise561 import prepare, mem, FEATURES
from .chance559 import normalize, solve
from .krug558_560 import K, ROOT, day, order, START, execute, warmup

EXTRA = ('unbounded.csv','COEF.csv')


def preflight():
    paths = ['memory516','bv558','back558','compact519','event559','noise561','fit561','halves562','schur562','transfer562',
             'peer563','parts563']
    subprocess.run([sys.executable,'-m','pytest','-q',*[f'tests/gl3v_gibrid/test_{p}.py'
                                                     for p in paths]],check=True)


def fields(k,label):
    return noise.BASE+noise.EXTRA[k]+([] if label=='V' else [noise.X[k]])


def estimate(block):
    g = block[block.date.ge(START)].sort_values('date')
    n = len(g)
    if n<22:
        return n,None
    b,y,j = g[['B','y','jump']].to_numpy().T
    if not ((j>=0)&(j<=y)&(b>0)).all():
        raise ValueError('target')
    cont,excess = (y-j)/b,j/b
    total = fsum(cont+excess)
    share = fsum(cont)/total if total>0. else .5
    c = (fsum(cont)+22*share)/(n+22)
    d = (fsum(excess)+22*(1.-share))/(n+22)
    response = y/b-(c+d)
    fits = {}
    counts = {}
    for k in K:
        eligible = g[noise.OK[k]].to_numpy()
        if not np.isin(eligible,[0,1]).all():
            raise ValueError('availability')
        use = eligible.astype(bool)
        counts[k] = int(use.sum())
        if counts[k]<22 or c==0.:
            continue
        for label in ('P','V','T'):
            target = excess-d if label=='T' else response
            fits[k,label] = solve(g.loc[use,fields(k,label)].to_numpy(),target[use])
    return n,(c,d,counts,fits)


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


def predict(g,s,k,label):
    c,d,_,fits = s
    pars,beta,_ = fits[k,label]
    z = normalize(g[fields(k,label)].to_numpy(),pars)[0]
    offset,base = (c,d) if label=='T' else (0.,c+d)
    raw = base+np.einsum('ij,j->i',z,beta)
    return g.B.to_numpy()*(offset+np.maximum(.01*base,raw)),int((raw<.01*base).sum())


def direction(y,f,v):
    gap = y*(1./f-1./v)+np.log(f/v)
    return dict(down=fsum(gap[f<v]),up=fsum(gap[f>v]))


def adjust(q,h,model,extra=False):
    stat,result = model
    out = mem.frame(q)
    for k in K:
        out[f'u{k}'] = np.nan
    rows = []
    for t,g in q.groupby('ticker'):
        fallback,(n,s) = mem.fallback(g,h,t,stat,result,(0,None))
        out.loc[g.index] = np.repeat(fallback[:,None],len(out.columns),axis=1)
        ix = g.index[g.B.notna()&g.date.ge(START)] if s else g.index[:0]
        if len(ix):
            level = g.loc[ix,'B'].to_numpy()*(s[0]+s[1])
            out.loc[ix,out.columns[1:]] = np.repeat(level[:,None],len(out.columns)-1,axis=1)
        for k in K:
            valid = s is not None and (k,'P') in s[3]
            active = g.loc[ix].loc[lambda a:a[noise.OK[k]].eq(1)] if valid else g.iloc[:0]
            slope = s[3][k,'P'][1][-1] if valid else 0.
            info = dict(h=h,ticker=t,k=k,n=n,eligible=s[2][k] if s else 0,
                        available=len(active),changed=0,changed_v=0,beta=slope,
                        sign=int(np.sign(slope)),floor_p=0,floor_t=0,floor_v=0,down=0.,up=0.)
            if len(active):
                f,info['floor_p'] = predict(active,s,k,'P')
                v,info['floor_v'] = predict(active,s,k,'V')
                direct,info['floor_t'] = predict(active,s,k,'T')
                before = out.loc[active.index,'v0'].to_numpy()
                out.loc[active.index,[k,f'd{k}',f'u{k}']] = np.column_stack((f,direct,v))
                info['changed'] = int((abs(np.log(f/before))>1.e-12).sum())
                info['changed_v'] = int((abs(np.log(f/v))>1.e-12).sum())
                if extra:
                    if not active.y.gt(0.).all():
                        raise ValueError('validation support')
                    info.update(direction(active.y.to_numpy(),f,v))
            rows.append(info)
    if not (out[q.B.notna()].gt(0)&np.isfinite(out[q.B.notna()])).all(axis=None):
        raise ValueError('incomplete')
    return out,rows


def parameters(end,cut):
    rows = []
    for (h,t),(_,_,(n,s)) in trained(end,cut)[1].items():
        for k in K:
            for label in ('P','V','T'):
                row = dict(cut=str(cut.date()),h=h,ticker=t,k=k,model=label,n=n,active=False)
                if s:
                    c,d,counts,fits = s
                    row.update(c=c,d=d,eligible=counts[k],active=(k,label) in fits)
                    if row['active']:
                        _,beta,residual = fits[k,label]
                        row.update(residual=residual,**{f'b{i}':b for i,b in enumerate(beta)})
                rows.append(row)
    if len(rows)!=459:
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
    cols = 'cut h ticker k model n c d eligible active residual'.split()+[f'b{i}' for i in range(18)]
    table = pd.DataFrame([r for cut in sorted(unique) for r in unique[cut]],columns=cols)
    if all_cuts and table.iloc[:5967].to_csv(index=False)!=(ROOT/'early_561/COEF.csv').read_text():
        raise ValueError('prefix mismatch')
    return table


def early(check):
    path = ROOT/'early_561'
    path.mkdir(exist_ok=True,parents=True)
    scores,detail,parts = [],[],[]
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
                v,rows = adjust(z,h,model,True)
                def loss(col):
                    ratio = z.y/v[col]
                    return (ratio-np.log(ratio)-1).groupby(z.ticker).mean().mean()
                base = (z.r-np.log(z.r)-1).groupby(z.ticker).mean().mean()
                for k in K:
                    value = loss(k)
                    scores.append(dict(branch=b,block=str(block),h=h,k=k,n=len(z),zeros=len(g)-len(z),
                         base=base,model=value,delta=value-base,names=z.ticker.nunique(),
                         control=loss(0),v0=loss('v0'),diagonal=loss(f'd{k}'),unbounded=loss(f'u{k}')))
                if block==blocks[-1]:
                    detail.extend(dict(branch=b,**row) for row in rows)
                    for rule,col in [('C',0),('I','v0'),*[(f'P{k}',k) for k in K]]:
                        parts.append(dict(branch=b,h=h,rule=rule,**day.decompose(z,v[col])))
    val = pd.DataFrame(scores)
    ref = pd.read_csv(ROOT/'early_560/validation.csv',float_precision='round_trip')
    cols = ['branch','block','h','k','n','zeros','names','control','v0']
    pd.testing.assert_frame_equal(val[cols],ref[cols],check_exact=True)
    unbounded = val[['branch','block','h','k']].assign(loss=val.pop('unbounded'))
    for name,value in [('COEF',coefficients(False)),('validation',val),('diagnostics',detail),
                       ('unbounded',unbounded),('decomposition',parts)]:
        day.save(path/f'{name}.csv',pd.DataFrame(value).to_csv(index=False),check)


if __name__=='__main__':
    from .round_batch import guard
    check = '--check' in sys.argv
    if '--all-cuts' in sys.argv:
        (ROOT/'deep_561').mkdir(exist_ok=True)
        day.save(ROOT/'deep_561/COEF.csv',coefficients(True).to_csv(index=False),check)
    else:
        guard(561,check,561)
        preflight()
        early(check)

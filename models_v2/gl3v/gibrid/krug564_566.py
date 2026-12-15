"""K567. Matched intraday controls and horizon-specific personal QLIKE steps."""
import subprocess
from functools import lru_cache
from math import fsum
import sys
import numpy as np
import pandas as pd

from . import mass560 as mass, path564 as paths, schur562 as schur
from .mass560 import audit, mem, KEY
from .chance559 import normalize
from .krug558_560 import K, ROOT, day, order, START
from .krug558_560 import warmup, execute

EXTRA = ('unbounded.csv','COEF.csv')
FEATURES = [*mass.FEATURES,*paths.COLUMNS]


def preflight():
    checks = ('memory516','bv558','back558','compact519','event559','schur562',
              'transfer562','path564','fit564','match565','fit565','spell566')
    subprocess.run([sys.executable,'-m','pytest','-q',*[f'tests/gl3v_gibrid/test_{name}.py'
                                                      for name in checks]],check=True)


def fields(k,label,spec=paths):
    return mass.BASE+spec.W[k]+{'V':[], 'T':[spec.T[k]], 'P':[spec.X[k]]}[label]


def lag(raw,bars,spec=paths):
    value = spec.features(raw,bars)
    for _,g in raw.groupby('ticker'):
        if not g.date.is_monotonic_increasing:
            raise ValueError('order')
    return value.groupby(raw.ticker).shift(1)


@lru_cache(None)
def prepare(end):
    x,z,_ = mass.prepare(end)
    refs = pd.read_csv(audit.OUT/'sources.csv').set_index(['end','ticker'])
    bars = {t:audit.read(t,end) for t in x.ticker.unique()}
    if any(audit.digest(b)!=refs.loc[(end,t),'sha256'] for t,b in bars.items()):
        raise ValueError('A558 changed')
    prev = lag(x[KEY],bars)
    x = x.join(prev,validate='one_to_one')
    if not np.isfinite(x.loc[x.B.notna(),paths.COLUMNS]).all(axis=None):
        raise ValueError('missing lag')
    z = z.merge(x[KEY+paths.COLUMNS],on=KEY,how='left',validate='many_to_one')
    return x,z,None


def sample(block,spec=paths):
    g = block.loc[block.date.ge(START)].sort_values('date')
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
    r = y/b/(c+d)
    w,z = .5*(1.+r),(r-1.)/(r+1.)
    counts,fits = {},{}
    for k in K:
        ready = g[spec.OK[k]].to_numpy()
        if not np.isin(ready,[0.,1.]).all():
            raise ValueError('support')
        use = ready.astype(bool)
        counts[k] = int(use.sum())
        if counts[k]<22 or c==0.:
            continue
        if hasattr(spec,'profile'):
            fits.update(spec.profile(g.loc[use],k,w[use],z[use],c+d))
            continue
        for label in ('P','V','T'):
            x,pars = normalize(g.loc[use,fields(k,label,spec)].to_numpy())
            lhs = schur.gram(x,w[use])+22.*np.eye(x.shape[1])
            rhs = np.einsum('ij,i->j',x,w[use]*z[use])
            beta = np.linalg.solve(lhs,rhs)
            error = np.max(np.abs(np.einsum('ij,j->i',lhs,beta)-rhs))
            if not error<=1.e-9*max(1.,np.max(np.abs(rhs))):
                raise ArithmeticError('normal equation error')
            fits[k,label] = pars,beta,error,0.
    return n,(c,d,counts,fits)


def panel(frame,spec=paths):
    params = {t:sample(g,spec) for t,g in frame.groupby('ticker')}
    return spec.join(params) if hasattr(spec,'join') else params


def fit(data,cut,spec=paths):
    if cut<=START:
        raise ValueError('cut')
    stat,result = day.fit(data,cut),{}
    for h,frame in mem.mature(data,cut).groupby('h'):
        params = panel(frame,spec)
        for t,block in frame.groupby('ticker'):
            p,width,_ = order.controls(block,h,stat[h].loc[t,22])
            result[h,t] = p,width,params[t]
    return stat,result


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def predict(g,s,k,label,spec=paths):
    if (label!='V' or getattr(spec,'all_forecasts',False)) and hasattr(spec,'forecast'):
        return spec.forecast(g,s,k,label)
    pars,beta,_,_ = s[3][k,label]
    names = fields(k,label,spec)
    z = normalize(g[names].to_numpy(),pars)[0]
    t = np.einsum('ij,j->i',z,beta)
    with np.errstate(over='raise',invalid='raise'):
        f = g.B.to_numpy()*(s[0]+s[1])*np.exp(2.*np.arcsinh(t))
    return f,int((abs(t)>=1.).sum()),float(max(abs(t)))


def adjust(q,h,model,extra=False,spec=paths):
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
            active = g.loc[ix] if valid else g.iloc[:0]
            active = active[active[spec.OK[k]].eq(1)]
            slope = s[3][k,'P'][1][-1] if valid else 0.
            sign = int(np.sign(slope))
            if valid and hasattr(spec,'sign'):
                slope,sign = spec.sign(s,k)
            info = dict(h=h,ticker=t,k=k,n=n,eligible=s[2][k] if s else 0,
                        available=len(active),changed=0,changed_v=0,changed_t=0,
                        beta=slope,sign=sign)
            preds = []
            for label in ('p','v','t'):
                f,m,a = predict(active,s,k,label.upper(),spec) if len(active) else (None,0,0.)
                info['outer_'+label],info['max_'+label] = m,a
                preds.append(f)
            if len(active):
                f,v,direct = preds
                before = out.loc[active.index,'v0'].to_numpy()
                out.loc[active.index,[k,f'd{k}',f'u{k}']] = np.column_stack((f,direct,v))
                for suffix,base in zip(('','_v','_t'),(before,v,direct)):
                    info['changed'+suffix] = int((abs(np.log(f/base))>1.e-12).sum())
            rows.append(info)
    if not (out[q.B.notna()].gt(0)&np.isfinite(out[q.B.notna()])).all(axis=None):
        raise ValueError('incomplete')
    return out,rows


def parameters(end,cut,trainer=trained):
    rows = []
    for (h,t),(_,_,(n,s)) in trainer(end,cut)[1].items():
        for k in K:
            for label in ('P','V','T'):
                row = dict(cut=str(cut.date()),h=h,ticker=t,k=k,model=label,n=n,active=False)
                if s:
                    c,d,counts,fits = s
                    row.update(c=c,d=d,eligible=counts[k],active=(k,label) in fits)
                    if row['active']:
                        _,beta,residual,prior = fits[k,label]
                        row.update(prior=prior,residual=residual,**{f'b{i}':b for i,b in enumerate(beta)})
                rows.append(row)
    if len(rows)!=459:
        raise ValueError('coverage')
    return rows


def coefficients(all_cuts,number=564,trainer=trained):
    periods = [('2016-12-31','2015Q1','2016Q1'),('2018-12-31','2015Q1','2018Q1')]
    if all_cuts:
        periods += [('2025-12-31','2017Q2','2025Q4'),('2026-02-03','2017Q2','2026Q1')]
    unique = {}
    for end,start,stop in periods:
        for period in pd.period_range(start,stop,freq='Q'):
            cut = period.start_time
            rows = parameters(end,cut,trainer)
            if unique.setdefault(cut,rows)!=rows:
                raise ValueError('prefix')
    cols = 'cut h ticker k model n c d eligible active prior residual'.split()+[f'b{i}' for i in range(17)]
    table = pd.DataFrame([r for cut in sorted(unique) for r in unique[cut]],columns=cols)
    if all_cuts and table.iloc[:5967].to_csv(index=False)!=(ROOT/f'early_{number}/COEF.csv').read_text():
        raise ValueError('prefix mismatch')
    return table


def early(check,number=564,trainer=trained,source=prepare,spec=paths):
    path = ROOT/f'early_{number}'
    path.mkdir(exist_ok=True,parents=True)
    scores,detail,parts = [],[],[]
    for b in ('full','T2019'):
        year = day.VAL[b]
        data = source(f'{year}-12-31')
        pairs = data[1]
        blocks = list(pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'))+[pd.Period(str(year),freq='Y')]
        for block in blocks:
            model = trainer(f'{year}-12-31',block.start_time)
            sample = pairs[pairs.date.ge(block.start_time)&pairs.tp.le(block.end_time)]
            for h,g in sample.groupby('h'):
                z = g[g.y.gt(0)]
                if getattr(spec,"cross_section",False):
                    v,rows = spec.adjust(z,h,model,True)
                else:
                    v,rows = adjust(z,h,model,True,spec)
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
    ref = pd.read_csv(ROOT/'early_561/validation.csv',float_precision='round_trip')
    cols = ['branch','block','h','k','n','zeros','names','control','v0']
    pd.testing.assert_frame_equal(val[cols],ref[cols],check_exact=True)
    unbounded = val[['branch','block','h','k']].assign(loss=val.pop('unbounded'))
    for name,value in [('COEF',coefficients(False,number,trainer)),('validation',val),('diagnostics',detail),
                       ('unbounded',unbounded),('decomposition',parts)]:
        day.save(path/f'{name}.csv',pd.DataFrame(value).to_csv(index=False),check)


if __name__=='__main__':
    from .round_batch import guard
    check = '--check' in sys.argv
    if '--all-cuts' in sys.argv:
        guard(564,True,564)
        if not (ROOT/'early_564/DECISION.md').is_file():
            raise ValueError('early results not locked')
        (ROOT/'deep_564').mkdir(exist_ok=True)
        day.save(ROOT/'deep_564/COEF.csv',coefficients(True).to_csv(index=False),check)
    else:
        guard(564,check,564)
        preflight()
        early(check)

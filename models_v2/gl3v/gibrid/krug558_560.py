"""K561. Filtered continuous variation vs level, total Y and last measurement."""
from functools import lru_cache
from math import fsum
import sys
import subprocess
import numpy as np
import pandas as pd

from . import filter558 as filt, krug549_551 as mem
from .filter558 import FEATURES,prepare,START
from .krug549_551 import K, ROOT, day, order, warmup, execute

EXTRA = ('unbounded.csv','scales.csv','calibration.csv','COEF.csv')
RIDGE = 22./12
MODELS = ('P','T','V')


def preflight():
    paths = ['memory516','bv558','filter558','back558','compact519','event559','mass560','size560']
    subprocess.run([sys.executable,'-m','pytest','-q',*[f'tests/gl3v_gibrid/test_{p}.py'
                                                     for p in paths]],check=True)


def predictors(g,h,k,pars):
    a,b,u,v = filt.moments(g,h,k,pars)
    return filt.score(a,b),filt.score(u,v)


def stats(g,h,pars):
    z = g[g.date.ge(START)].sort_values('date')
    n = len(z)
    if n<22:
        return n,None
    b = z.B.to_numpy()
    jump = z.jump.to_numpy()
    y = z.y.to_numpy()
    if not ((jump>=0)&(jump<=y)&(b>0)).all():
        raise ValueError('invalid parts')
    c,d = (y-jump)/b,jump/b
    r = c+d
    total = fsum(r)
    share = fsum(c)/total if total>0. else .5
    level = (fsum(c)+22*share)/(n+22)
    extra = (fsum(d)+22*(1.-share))/(n+22)
    rows = {}
    for k in K:
        x,last = predictors(z,h,k,pars)
        for label,u,w in zip(MODELS,(c-level,r-(level+extra),c-level),(x,x,last)):
            rows[k,label] = dict(c=level,d=extra,H=fsum(w*w),G=fsum(w*u),sd_x=np.std(w))
    return n,rows


def finish(rows):
    for t,(n,terms) in sorted(rows.items()):
        if terms is None:
            continue
        for key,z in terms.items():
            peers = [v[key] for s,(_,v) in sorted(rows.items()) if t!=s and v is not None]
            parent = fsum(p['G'] for p in peers)/(RIDGE+fsum(p['H'] for p in peers))
            bound = 1.98*(z['c']+(z['d'] if key[1]=='T' else 0.))
            raw = (z['G']+RIDGE*parent)/(z['H']+RIDGE)
            beta = max(-bound,min(raw,bound))
            if not np.isfinite([z['G'],z['H'],parent,raw,beta]).all():
                raise ValueError('invalid slope')
            z.update(parent=parent,beta=beta,limited=abs(raw)>bound)


def fit(data,cut):
    if cut<=START:
        raise ValueError('measurement window')
    base = day.fit(data,cut)
    train = mem.mature(data,cut)
    pars = data[2][0]
    result = {}
    for h,block in train.groupby('h'):
        rows = {}
        for t,g in block.groupby('ticker'):
            p,width,_ = order.controls(g,h,base[h].loc[t,22])
            rows[t] = stats(g,h,pars)
            result[h,t] = p,width,rows[t]
        finish(rows)
    return base,result,pars


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def adjust(q,h,model):
    stat,result,pars = model
    out = mem.frame(q)
    for k in K:
        out[f'u{k}'] = np.nan
    rows = []
    for t,g in q.groupby('ticker'):
        fallback,(n,terms) = mem.fallback(g,h,t,stat,result,(0,None))
        out.loc[g.index] = np.repeat(fallback[:,None],len(out.columns),axis=1)
        active = g[g.B.notna()&g.date.ge(START)] if terms is not None else g.iloc[:0]
        for k in K:
            info = dict(h=h,ticker=t,k=k,n=n,available=len(active),changed=0,
                        mean_x=np.nan,sd_x=np.nan,missing=0)
            if len(active):
                x,last = predictors(active,h,k,pars)
                b = active.B.to_numpy()
                level = terms[k,'P']['c']+terms[k,'P']['d']
                cols = ['v0',k,f'd{k}',f'u{k}']
                preds = [b*level]+[b*(level+terms[k,label]['beta']*w)
                                   for label,w in zip(MODELS,(x,x,last))]
                if not (np.isfinite(preds)&(np.asarray(preds)>0.)).all():
                    raise ValueError('prediction')
                out.loc[active.index,cols] = np.column_stack(preds)
                info.update(changed=int((abs(np.log(preds[1]/preds[0]))>1.e-12).sum()),
                            mean_x=x.mean(),sd_x=x.std(),missing=int(active[f'missing{k}'].sum()))
            rows.append(info)
    return out,rows


def parameters(end,cut):
    coeff = []
    for (h,t),(_,_,(n,terms)) in trained(end,cut)[1].items():
        for k in K:
            for label in MODELS:
                entry = dict(cut=str(cut.date()),h=h,ticker=t,k=k,model=label,n=n)
                if terms is not None:
                    entry.update(terms[k,label])
                coeff.append(entry)
    if len(coeff)!=459:
        raise ValueError('coverage')
    return coeff


def exports(all_cuts):
    periods = [('2016-12-31','2015Q1','2016Q1'),('2018-12-31','2015Q1','2018Q1')]
    if all_cuts:
        periods += [('2025-12-31','2017Q2','2025Q4'),('2026-02-03','2017Q2','2026Q1')]
    unique,constants = {},{}
    for end,start,stop in periods:
        pars,info = prepare(end)[2]
        frames = dict(scales=info,calibration=pd.DataFrame([dict(k=k,**v) for k,v in pars.items()]))
        for name,val in frames.items():
            csv = val.to_csv(index=False)
            if csv!=constants.setdefault(name,csv):
                raise ValueError('measurement constants')
        for period in pd.period_range(start,stop,freq='Q'):
            cut = period.start_time
            rows = parameters(end,cut)
            if unique.setdefault(cut,rows)!=rows:
                raise ValueError('prefix mismatch')
    columns = 'cut h ticker k model n c d H G parent beta limited sd_x'.split()
    table = pd.DataFrame([r for cut in sorted(unique) for r in unique[cut]],columns=columns)
    if all_cuts and table.iloc[:5967].to_csv(index=False)!=(ROOT/'early_558/COEF.csv').read_text():
        raise ValueError('early coefficients')
    return constants,table


def early(check):
    path = ROOT/'early_558'
    path.mkdir(exist_ok=True,parents=True)
    scores,detail,parts = [],[],[]
    for b in ('full','T2019'):
        r,d = day.validation(b,sys.modules[__name__])
        scores.extend(r)
        detail.extend(d)
        year = day.VAL[b]
        data = prepare(f'{year}-12-31')
        cut = pd.Timestamp(year,1,1)
        model = fit(data,cut)
        z = data[1]
        for h,g in z[(z.date>=cut)&(z.tp.dt.year==year)&(z.y>0)].groupby('h'):
            v = adjust(g,h,model)[0]
            for rule,col in [('C',0),('I','v0'),*[(f'P{k}',k) for k in K]]:
                parts.append(dict(branch=b,h=h,rule=rule,**day.decompose(g,v[col])))
    val = pd.DataFrame(scores)
    ref = pd.read_csv(ROOT/'early_557/validation.csv',float_precision='round_trip')
    np.testing.assert_array_equal(val.control,ref.control)
    unbounded = val[['branch','block','h','k']].assign(loss=val.pop('unbounded'))
    constants,table = exports(False)
    for name,value in constants.items():
        day.save(path/f'{name}.csv',value,check)
    for name,value in [('COEF',table),('validation',val),('diagnostics',pd.DataFrame(detail)),
                       ('unbounded',unbounded),('decomposition',pd.DataFrame(parts))]:
        day.save(path/f'{name}.csv',value.to_csv(index=False),check)


if __name__=='__main__':
    from .round_batch import guard
    check = '--check' in sys.argv
    if '--all-cuts' in sys.argv:
        constants,table = exports(True)
        for name,value in constants.items():
            day.save(ROOT/f'early_558/{name}.csv',value,True)
        day.save(ROOT/'deep_558/COEF.csv',table.to_csv(index=False),check)
    else:
        guard(558,check,558)
        preflight()
        early(check)

"""K563. Conditional excess scale at a fixed, security-specific incidence."""
from functools import lru_cache
from math import fsum
import sys
import numpy as np
import pandas as pd

from . import mass560 as mass
from .mass560 import mem, prepare, FEATURES
from .chance559 import normalize
from .krug558_560 import K, ROOT, day, order, START


EXTRA = ('unbounded.csv','extra.csv','severity.csv','COEF.csv')
LABEL = {5:'PVT',22:'PVTU',63:'MRTU'}


def fields(k,label):
    return mass.BASE+mass.EXTRA[k]+([mass.X[k]] if k!=63 and label!='V' else [])


def regress(z,y,parent=0.):
    lhs = np.einsum('ij,ik->jk',z,z)+22.*np.eye(z.shape[1])
    rhs = np.einsum('ij,i->j',z,y)
    rhs[-1] += 22.*parent
    beta = np.linalg.solve(lhs,rhs)
    resid = np.max(np.abs(lhs@beta-rhs))
    if not resid<=1.e-9*max(1.,np.max(np.abs(rhs))):
        raise ArithmeticError('normal equations')
    return beta,resid


def estimate(block):
    g = block[block.date.ge(START)].sort_values('date')
    n = len(g)
    if n<22:
        return n,None
    b,y,j = g[['B','y','jump']].to_numpy().T
    if not ((j>=0)&(j<=y)&(b>0)).all():
        raise ValueError('target')
    cont,excess = (y-j)/b,j/b
    pos = j>0.
    D = excess[pos]
    total = fsum(cont+excess)
    share = fsum(cont)/total if total>0. else .5
    c = (fsum(cont)+22*share)/(n+22)
    d = (fsum(excess)+22*(1.-share))/(n+22)
    q = (len(D)+1.)/(n+2.)
    tail = D[D>1.]-1.
    s = dict(c=c,d=d,q=q,hits=len(D),tail=len(tail),active=22<=len(D)<n and c>0.,
             largest=max(tail)/fsum(tail) if len(tail) else 0.,fits={},parent=0.)
    if not s['active']:
        return n,s
    body = np.minimum(D,1.)
    s.update(A=fsum(D)/len(D),M=fsum(body)/len(D),r=len(tail)/len(D),
             L=fsum(tail)/len(tail) if len(tail) else 0.)
    target = {'M':body-s['M'],'R':(D>1.).astype(float)-s['r'],'T':excess-d}
    for k in K:
        for label in LABEL[k]:
            design = g[fields(k,label)].to_numpy()
            z,params = normalize(design if label=='T' else design[pos])
            response = target.get(label,D-d/q)
            if (k,label)==(22,'P'):
                x = z[:,-1]
                s.update(H=fsum(x*x),G=fsum(x*response),pending=(params,z,response))
            else:
                s['fits'][k,label] = (params,*regress(z,response))
    return n,s


def finish(rows):
    live = {t:s for t,(_,s) in rows.items() if s and s['active']}
    for t,s in live.items():
        others = [v for u,v in sorted(live.items()) if t!=u]
        pars,z,y = s.pop('pending')
        if not pars[2][-1]:
            s['parent'] = fsum(o['G'] for o in others)/(22.+fsum(o['H'] for o in others))
        s['fits'][22,'P'] = (pars,*regress(z,y,s['parent']))


def fit(data,cut):
    if cut<=START:
        raise ValueError('cut')
    stat,result = day.fit(data,cut),{}
    for h,group in mem.mature(data,cut).groupby('h'):
        rows = {}
        for t,g in group.groupby('ticker'):
            p,width,_ = order.controls(g,h,stat[h].loc[t,22])
            rows[t] = estimate(g)
            result[h,t] = p,width,rows[t]
        finish(rows)
    return stat,result


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def scales(g,s,k):
    def slope(label):
        params,beta,_ = s['fits'][k,label]
        z = normalize(g[fields(k,label)].to_numpy(),params)[0]
        return np.einsum('ij,j->i',z,beta)
    a0 = s['d']/s['q']
    def floor(x):
        return np.maximum(.01*a0,x)
    result = dict(T=np.maximum(.01*s['d'],s['d']+slope('T')))
    if k==63:
        body = np.clip(s['M']+slope('M'),0.,1.)
        rate = np.clip(s['r']+slope('R'),0.,1.)
        result.update(P=floor((body+rate*s['L'])*a0/s['A']),
                      V=floor((body+s['r']*s['L'])*a0/s['A']),rate=rate)
    else:
        result.update(P=floor(a0+slope('P')),V=floor(a0+slope('V')))
    if k!=5:
        result['U'] = floor(a0+slope('U'))
    return result


def evaluate(g,s,k,a):
    y,j,b = g[['y','jump','B']].to_numpy().T
    pos = j>0.
    D = j[pos]/b[pos]
    def qlike(pred):
        ratio = D/pred
        return float(np.mean(ratio-np.log(ratio)-1.)) if len(D) else np.nan
    a0 = s['d']/s['q']
    false = (a['P']>a0)&~pos
    keep = false&(y>0)
    f = b[keep]*(s['c']+s['q']*a['P'][keep])
    level = b[keep]*(s['c']+s['d'])
    diff = y[keep]*(1./f-1./level)+np.log(f/level)
    row = dict(hits=len(D),tail=int((D>1.).sum()),size_p=qlike(a['P'][pos]),
               size_v=qlike(a['V'][pos]),size0=qlike(a0),
               false=int(false.sum()),false_n=int(keep.sum()),false_loss=fsum(diff))
    if k==63 and len(D):
        row.update(brier=np.mean((a['rate'][pos]-(D>1.))**2),
                   brier0=np.mean((s['r']-(D>1.).astype(float))**2))
    return row


def adjust(q,h,model,extra=False):
    stat,result = model
    out = mem.frame(q)
    for col in ['u5','u22','u63','a22','a63']:
        out[col] = np.nan
    rows,diag = [],[]
    for t,g in q.groupby('ticker'):
        fallback,(n,s) = mem.fallback(g,h,t,stat,result,(0,None))
        out.loc[g.index] = np.repeat(fallback[:,None],len(out.columns),axis=1)
        ix = g.index[g.B.notna()&g.date.ge(START)] if s else g.index[:0]
        if len(ix):
            b = g.loc[ix,'B'].to_numpy()
            level = b*(s['c']+s['d'])
            out.loc[ix,out.columns[1:]] = np.repeat(level[:,None],len(out.columns)-1,axis=1)
        active = g.loc[ix] if len(ix) and s['active'] else g.iloc[:0]
        for k in K:
            info = dict(h=h,ticker=t,k=k,n=n,available=len(active),changed=0)
            row = dict(h=h,ticker=t,k=k,n=len(active),inactive=len(g)-len(active))
            if len(active):
                a = scales(active,s,k)
                f = b*(s['c']+s['q']*a['P'])
                out.loc[ix,k] = f
                out.loc[ix,f'd{k}'] = b*(s['c']+a['T'])
                out.loc[ix,f'u{k}'] = b*(s['c']+s['q']*a['V'])
                if k!=5:
                    out.loc[ix,f'a{k}'] = b*(s['c']+s['q']*a['U'])
                info['changed'] = int((abs(np.log(f/level))>1.e-12).sum())
                if extra:
                    row.update(evaluate(active,s,k,a))
            rows.append(info)
            diag.append(row)
    if not (out[q.B.notna()].gt(0)&np.isfinite(out[q.B.notna()])).all(axis=None):
        raise ValueError('incomplete')
    return (out,rows,diag) if extra else (out,rows)


def parameters(end,cut):
    rows = []
    for (h,t),(_,_,(n,s)) in trained(end,cut)[1].items():
        for k in K:
            for label in LABEL[k]:
                row = dict(cut=str(cut.date()),h=h,ticker=t,k=k,model=label,n=n,active=False)
                if s:
                    row.update({name:value for name,value in s.items() if name!='fits'})
                    if s['active']:
                        _,beta,residual = s['fits'][k,label]
                        row.update(residual=residual,**{f'b{i}':b for i,b in enumerate(beta)})
                rows.append(row)
    if len(rows)!=561:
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
    cols = 'cut h ticker k model n c d q active hits tail largest A M r L H G parent residual'.split()+[f'b{i}' for i in range(10)]
    table = pd.DataFrame([r for cut in sorted(unique) for r in unique[cut]],columns=cols)
    if all_cuts and table.iloc[:7293].to_csv(index=False)!=(ROOT/'early_560/COEF.csv').read_text():
        raise ValueError('prefix mismatch')
    return table


def early(check):
    path = ROOT/'early_560'
    path.mkdir(exist_ok=True,parents=True)
    scores,detail,parts,runs,prob = [],[],[],[],[]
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
                for k in (22,63):
                    runs.append(dict(branch=b,block=str(block),h=h,k=k,loss=loss(f'a{k}')))
                if block==blocks[-1]:
                    detail.extend(dict(branch=b,**row) for row in rows)
                    for rule,col in [('C',0),('I','v0'),*[(f'P{k}',k) for k in K]]:
                        parts.append(dict(branch=b,h=h,rule=rule,**day.decompose(z,v[col])))
                    _,_,a = adjust(g,h,model,True)
                    prob.extend(dict(branch=b,**row) for row in a)
    val = pd.DataFrame(scores)
    ref = pd.read_csv(ROOT/'early_559/validation.csv',float_precision='round_trip')
    cols = ['branch','block','h','k','n','zeros','names','control','v0']
    pd.testing.assert_frame_equal(val[cols],ref[cols],check_exact=True)
    unbounded = val[['branch','block','h','k']].assign(loss=val.pop('unbounded'))
    for name,value in [('COEF',coefficients(False)),('validation',val),('diagnostics',detail),
                       ('unbounded',unbounded),('decomposition',parts),('extra',runs),
                       ('severity',prob)]:
        day.save(path/f'{name}.csv',pd.DataFrame(value).to_csv(index=False),check)


if __name__=='__main__':
    from .round_batch import guard
    from .krug558_560 import preflight
    check = '--check' in sys.argv
    if '--all-cuts' in sys.argv:
        day.save(ROOT/'deep_560/COEF.csv',coefficients(True).to_csv(index=False),check)
    else:
        guard(558,check,560)
        preflight()
        early(check)

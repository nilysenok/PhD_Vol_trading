"""K566. Ordered conditional moments, change of measure, and tail routing."""
from functools import lru_cache
from math import fsum
import sys
import numpy as np
import pandas as pd

from . import mass560 as mass, peer563 as peer
from .mass560 import mem, KEY
from .chance559 import normalize
from .krug558_560 import K, ROOT, day, order, START
from .krug561_563 import preflight

EXTRA = ('unbounded.csv','extra.csv','COEF.csv')
FEATURES = [*mass.FEATURES,*peer.M]
Z = mass.BASE+peer.M
MODELS = 'I A Q C D T R known market personal market_swap personal_swap P22 V22'.split()


@lru_cache(None)
def prepare(end):
    x,z,_ = mass.prepare(end)
    raw = mass.audit.matrix(end)
    pd.testing.assert_frame_equal(x[KEY],raw[KEY],check_exact=True)
    daily = peer.features(raw.assign(B=x.B))
    x = x.join(daily,validate='one_to_one')
    z = z.merge(x[KEY+peer.M],on=KEY,how='left',validate='many_to_one')
    return x,z,None


def project(t):
    """Min-max representation of decreasing isotonic regression for three points."""
    a,b,c = t.T
    ab,bc,abc = (a+b)/2.,(b+c)/2.,(a+b+c)/3.
    high = np.maximum.reduce([a,ab,abc])
    middle = np.minimum(np.maximum(ab,abc),np.maximum(b,bc))
    low = np.minimum.reduce([c,bc,abc])
    return np.column_stack((high,middle,low)).clip(0.,1.)


def regress(x,y,w=None):
    if w is None:
        w = np.ones(len(x))
        center = y.mean()
    else:
        if w.sum()==0.:
            return np.zeros(x.shape[1]),0.
        center = np.average(y,weights=w)
        x = x-np.average(x,axis=0,weights=w)
    lhs = np.einsum('ij,ik->jk',x,x*w[:,None])+22.*np.eye(x.shape[1])
    rhs = np.einsum('ij,i->j',x,w*(y-center))
    beta = np.linalg.solve(lhs,rhs)
    err = max(abs(np.einsum('ij,j->i',lhs,beta)-rhs))
    if not err<=1.e-9*max(1.,max(abs(rhs))):
        raise ArithmeticError('normal equations')
    return beta,err


def estimate(g):
    g = g.sort_values('date')
    n = len(g)
    if n<22:
        return n,None
    b,y,j = g[['B','y','jump']].to_numpy().T
    if not ((j>=0)&(j<=y)&(b>0)).all():
        raise ValueError('target')
    C,D,R = (y-j)/b,j/b,y/b
    total = fsum(C+D)
    share = fsum(C)/total if total>0. else .5
    c = (fsum(C)+22*share)/(n+22)
    d = (fsum(D)+22*(1.-share))/(n+22)
    A,T,I,Q = np.minimum(D,1.),np.maximum(D-1.,0.),(D>0.).astype(float),(D>1.).astype(float)
    tm,ti,tu = g[['Tm','Ti','Tu']].to_numpy().T
    np.testing.assert_array_equal(tm+ti+tu,T)
    stats = dict(c=c,d=d,tail=int(Q.sum()),common=int((tm>0).sum()),
                 personal=int((ti>0).sum()),unknown=int((tu>0).sum()),
                 n_eff=fsum(R)**2/fsum(R*R) if fsum(R)>0. else 0.)
    severity = fsum(T)/stats['tail'] if stats['tail'] else 0.
    if not c:
        return n,(stats,severity,None,None,{})
    x,pars = normalize(g[Z].to_numpy())
    fits = {key:regress(x,v) for key,v in zip(MODELS[:8],[I,A,Q,C,D,T,R,tm+ti])}
    for terms in [('C','D','R'),('A','T','D')]:
        u,v,w = (fits[key][0] for key in terms)
        if max(abs(u+v-w))>1.e-9*max(1.,max(abs(u)),max(abs(v))):
            raise ArithmeticError('linear moment identity')
    for key,vec,design in [('market',tm,x[:,6:]),('personal',ti,x[:,:6]),
                           ('market_swap',tm,x[:,:6]),('personal_swap',ti,x[:,6:])]:
        fits[key] = regress(design,vec)
    frac = np.divide(D,R,out=np.zeros(n),where=R>0.)
    fits['P22'] = regress(x,frac,R)
    fits['V22'] = regress(x,frac,np.ones(n) if total>0. else R)
    return n,(stats,severity,pars,np.array([I.mean(),A.mean(),Q.mean()]),fits)


def train_rows(data,cut):
    rows = mem.mature(data,cut)
    rows = rows[rows.date.ge(START)]
    return rows.join(peer.classify(rows),validate='one_to_one')


def fit(data,cut):
    if cut<=START:
        raise ValueError('cut')
    stat,result = day.fit(data,cut),{}
    groups = train_rows(data,cut).groupby(['h','ticker'])
    for (h,t),block in mem.mature(data,cut).groupby(['h','ticker']):
        p,width,_ = order.controls(block,h,stat[h].loc[t,22])
        result[h,t] = p,width,estimate(groups.get_group((h,t))) if (h,t) in groups.groups else (0,None)
    return stat,result


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def predict(g,s,detail):
    stats,severity,pars,means,fits = s
    c,d = stats['c'],stats['d']
    ell = c+d
    B = g.B.to_numpy()
    x = normalize(g[Z].to_numpy(),pars)[0]
    def score(key,design=x):
        return np.einsum('ij,j->i',design,fits[key][0])
    def link(delta):
        return B*ell*np.exp(2.*np.arcsinh(delta/(2.*ell)))
    def nested(v):
        return link((v[:,1]-means[1])+severity*(v[:,2]-means[2]))
    moments = means+np.column_stack([score(k) for k in ('I','A','Q')])
    p = {5:nested(project(moments)),'u5':nested(moments.clip(0.,1.)),
         63:link(score('A')+score('market',x[:,6:])+score('personal',x[:,:6])),
         'u63':link(score('A')+score('market_swap',x[:,:6])+score('personal_swap',x[:,6:])),
         'U':link(score('R')),'K':link(score('A')+score('known')),'T0':link(score('D'))}
    diag = dict(violations=int((np.diff(moments,axis=1)>0).any(1).sum()))
    for key,col,field in [('P22',22,'score_p'),('V22','u22','score_v')]:
        share = (d/ell+score(key)).clip(0.,1.)
        p[col] = B*(2*c/((1.-share)+c/ell))
        if detail:
            if not g.y.gt(0.).all():
                raise ValueError('validation support')
            diag[field] = fsum(g.y.to_numpy()/B*(share-g.jump.to_numpy()/g.y.to_numpy())**2)
    return p,diag


def adjust(q,h,model,extra=False):
    stat,result = model
    out = pd.DataFrame(index=q.index,columns=[0,'v0',*K,'u5','u22','u63','U','K','T0'],dtype=float)
    rows = []
    for t,g in q.groupby('ticker'):
        fallback,(n,s) = mem.fallback(g,h,t,stat,result,(0,None))
        out.loc[g.index] = np.repeat(fallback[:,None],len(out.columns),axis=1)
        ix = g.index[g.B.notna()&g.date.ge(START)] if s else g.index[:0]
        info = dict(h=h,ticker=t,n=n,c=None,d=None,tail=0,common=0,personal=0,unknown=0,n_eff=0.,
                    available=0,changed5=0,changed22=0,changed63=0,violations=0,score_p=0.,score_v=0.)
        if s:
            info.update(s[0])
        if len(ix):
            level = g.loc[ix,'B'].to_numpy()*(info['c']+info['d'])
            out.loc[ix,out.columns[1:]] = np.repeat(level[:,None],len(out.columns)-1,axis=1)
            if info['c']>0.:
                p,d = predict(g.loc[ix],s,extra)
                info.update(d,available=len(ix))
                out.loc[ix,list(p)] = np.column_stack(list(p.values()))
                for k in K:
                    info[f'changed{k}'] = int((abs(np.log(p[k]/p[f'u{k}']))>1.e-12).sum())
        rows.append(info)
    if not (out[q.B.notna()].gt(0)&np.isfinite(out[q.B.notna()])).all(axis=None):
        raise ValueError('incomplete')
    return out,rows


def parameters(end,cut):
    rows = []
    for (h,t),(_,_,(n,s)) in trained(end,cut)[1].items():
        for label in MODELS:
            row = dict(cut=str(cut.date()),h=h,ticker=t,model=label,n=n,active=False)
            if s:
                stats,b,_,_,fits = s
                row.update(c=stats['c'],d=stats['d'],b=b,active=label in fits)
                if row['active']:
                    beta,residual = fits[label]
                    row.update(residual=residual,**{f'b{i}':v for i,v in enumerate(beta)})
            rows.append(row)
    if len(rows)!=714:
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
    cols = 'cut h ticker n c d b model active residual'.split()+[f'b{i}' for i in range(12)]
    table = pd.DataFrame([r for cut in sorted(unique) for r in unique[cut]],columns=cols)
    if all_cuts and table.iloc[:9282].to_csv(index=False)!=(ROOT/'early_563/COEF.csv').read_text():
        raise ValueError('prefix mismatch')
    return table


def early(check):
    path = ROOT/'early_563'
    path.mkdir(exist_ok=True,parents=True)
    scores,detail,parts,other = [],[],[],[]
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
                         control=loss(0),v0=loss('v0'),diagonal=loss('T0'),unbounded=loss(f'u{k}')))
                for k,key in [(5,'U'),(63,'K')]:
                    other.append(dict(branch=b,block=str(block),h=h,k=k,loss=loss(key)))
                if block==blocks[-1]:
                    detail.extend(dict(branch=b,**row) for row in rows)
                    for rule,col in [('C',0),('I','v0'),*[(f'P{k}',k) for k in K]]:
                        parts.append(dict(branch=b,h=h,rule=rule,**day.decompose(z,v[col])))
    val = pd.DataFrame(scores)
    ref = pd.read_csv(ROOT/'early_562/validation.csv',float_precision='round_trip')
    cols = ['branch','block','h','k','n','zeros','names','control','v0']
    pd.testing.assert_frame_equal(val[cols],ref[cols],check_exact=True)
    unbounded = val[['branch','block','h','k']].assign(loss=val.pop('unbounded'))
    for name,value in [('COEF',coefficients(False)),('validation',val),('diagnostics',detail),
                       ('unbounded',unbounded),('extra',other),('decomposition',parts)]:
        day.save(path/f'{name}.csv',pd.DataFrame(value).to_csv(index=False),check)


if __name__=='__main__':
    from .round_batch import guard
    check = '--check' in sys.argv
    if '--all-cuts' in sys.argv:
        (ROOT/'deep_563').mkdir(exist_ok=True)
        day.save(ROOT/'deep_563/COEF.csv',coefficients(True).to_csv(index=False),check)
    else:
        guard(561,check,563)
        preflight()
        early(check)

"""K539. Conditional event counts, assignment and co-occurrence severity."""
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from . import krug534_536 as settled, krug531_533 as spell, mark533 as mark
from .krug531_533 import KEY,K,ROOT,day

EXTRA = ('events.csv',)
CODES = [f'lag_{i}' for i in range(17)]
FEATURES = ['B','speed','transport',*CODES]


def before(calendar,dates):
    ix = calendar.index.searchsorted(dates,side='left')
    return np.vstack([np.full((1,17),2),calendar.to_numpy()])[ix]


def breadth(a):
    return np.where((a<2).any(1),1+np.minimum(2,(a==1).sum(1)),0)


def targets(calendar):
    label = calendar.stack().rename('J').reset_index()
    label['sync'] = (label.J==1)&(label.J.eq(1).groupby(label.date).transform('sum')>=2)
    return label.rename(columns={'date':'tp'})


@lru_cache(None)
def prepare(end):
    x,z,g = settled.profiles(end)
    x = x.copy()
    flags = np.empty(len(x),dtype=int)
    for _,b in x.groupby('ticker'):
        _,label = mark.event(np.abs(g[b.index]).mean(1))
        flags[b.index] = np.array([0,1,1,1,2])[label]
    calendar = x[KEY].assign(J=flags).pivot(index='date',columns='ticker',values='J')
    calendar = calendar.sort_index().sort_index(axis=1).fillna(2).astype(int)
    x[CODES] = before(calendar,x.date)
    z = z.merge(x[KEY+CODES],on=KEY,validate='many_to_one')
    z = z.merge(targets(calendar),on=['ticker','tp'],validate='many_to_one',how='left')
    assert z.J.notna().all() and (z.date<z.tp).all()
    return x,z,None


def balanced(a,l,b):
    goal = np.sum(a*b,axis=1)
    theta = logit(l)
    lo,hi = np.full(len(l),-64.),np.full(len(l),64.)
    def total(delta):
        return np.sum(a*expit(theta+delta[:,None]),axis=1)
    if not ((total(lo)<goal)&(total(hi)>goal)).all():
        raise ValueError('infeasible mass')
    for _ in range(80):
        mid = (lo+hi)/2
        left = total(mid)<goal
        lo,hi = np.where(left,mid,lo),np.where(left,hi,mid)
    p = expit(theta+((lo+hi)/2)[:,None])
    np.testing.assert_allclose(np.sum(p*a,axis=1),goal,rtol=0.,atol=1.e-12)
    return p


def params(r,j,sync,s,l):
    count = np.bincount(j,minlength=3)
    known,hits = count[0]+count[1],count[1]
    a,q = (known+2)/(len(j)+3),(hits+1)/(known+2)
    scale = (r.sum()+22)/(len(r)+22)
    mu = (np.bincount(j,weights=r,minlength=3)+22*scale)/(count+22)
    event = j==1
    def rate(x,k):
        return (np.bincount(x[event],minlength=k)+22*q)/(np.bincount(x[j!=2],minlength=k)+22)
    prior = (sync.sum()+1)/(hits+2)
    prob = (np.bincount(s[sync],minlength=4)+22*prior)/(np.bincount(s[event],minlength=4)+22)
    def severity(mask):
        return (r[mask].sum()+22*mu[1])/(mask.sum()+22)
    size = severity(event&~sync)*(1-prob)+severity(sync)*prob
    return dict(a=a,q=q,mu=mu,b=rate(s,4),l=rate(l,3),size=size,
                info=dict(n=len(j),known=known,events=hits))


def fit(data,cut):
    model = day.fit(data,cut)
    z = data[1]
    mature = z[(z.tp<cut)&~z.drop_train]
    result = {}
    for h in day.HS:
        frame = mature[mature.h==h]
        for i,t in enumerate(sorted(model[h].index)):
            g = frame[frame.ticker==t]
            stat = model[h].loc[t,22]
            p = spell.base_fit(g,stat) if len(g) else (stat,)
            r = g.y.to_numpy()/spell.baseline(g,h,*p)[1]
            a = g[CODES].to_numpy(dtype=int)
            result[h,t] = p,params(r,g.J.to_numpy(),g.sync.to_numpy(),breadth(a),a[:,i])
    return result


def rates(codes,all_params):
    s = breadth(codes)
    a = np.array([m['a'] for m in all_params])
    b = np.column_stack([m['b'][s] for m in all_params])
    l = np.column_stack([m['l'][codes[:,i]] for i,m in enumerate(all_params)])
    return s,b,balanced(a,l,b)


def adjust(q,h,model):
    names = sorted(t for j,t in model if j==h)
    codes,ix = np.unique(q[CODES].fillna(2).to_numpy(dtype=int),axis=0,return_inverse=True)
    s,b,u = rates(codes,[model[h,t][1] for t in names])
    v = pd.DataFrame(index=q.index,columns=[0,'v0',*K,'q',*[f'{j}{k}' for j in 'dps' for k in K]],dtype=float)
    details = []
    for t,g in q.groupby('ticker'):
        i = names.index(t)
        z = ix.reshape(-1)[q.index.get_indexer(g.index)]
        p,m = model[h,t]
        c = spell.baseline(g,h,*p)[1]
        a = m['a']
        low,high,unknown = m['mu']
        def level(prob,size):
            return c*((1-a)*unknown+a*((1-prob)*low+prob*size))
        d = level(m['q'],high)
        v.loc[g.index,0] = c
        v.loc[g.index,'v0'] = c
        v.loc[g.index,'q'] = m['q']
        for k in K:
            prob = (u if k==22 else b)[z,i]
            size = m['size'][s[z]] if k==63 else high
            value = level(prob,size)
            v.loc[g.index,k] = value
            v.loc[g.index,f'd{k}'] = d
            v.loc[g.index,f'p{k}'] = prob
            v.loc[g.index,f's{k}'] = size
            details.append(dict(h=h,ticker=t,k=k,**m['info'],
                    changed=int((abs(np.log(value/d))>1.e-12).sum())))
    return v,details


def events(branch):
    year = day.VAL[branch]
    data = prepare(f'{year}-12-31')
    cut = pd.Timestamp(year,1,1)
    model = fit(data,cut)
    z = data[1]
    for h,g in z[(z.date>=cut)&(z.tp.dt.year==year)&(z.y>0)].groupby('h'):
        v = adjust(g[KEY+FEATURES],h,model)[0]
        known,hit = g.J.lt(2),g.J.eq(1)
        def brier(p):
            return ((hit[known].astype(float)-p[known])**2).mean()
        for k in K:
            p = v[f'p{k}']
            alarm = known&p.ge(.2)
            false = alarm&~hit
            base = v[f'd{k}']
            ratio = v[k]/base
            diff = (g.y/base)*(1/ratio-1)+np.log(ratio)
            yield dict(branch=branch,h=h,k=k,n=len(g),known=known.sum(),events=hit.sum(),
                sync=g.sync.sum(),brier=brier(p),brier0=brier(v.q),alerts=alarm.sum(),
                false=false.sum(),cost=diff[false].sum()/len(g),
                mae=abs(g.y[hit]/v[0][hit]-v[f's{k}'][hit]).mean())


if __name__=='__main__':
    check = '--check' in sys.argv
    settled.preflight()
    day.early(536,sys.modules[__name__],check)
    rows = [r for b in ('full','T2019') for r in events(b)]
    path = ROOT/'early_536'
    day.save(path/'events.csv',pd.DataFrame(rows).to_csv(index=False),check)
    pd.testing.assert_series_equal(pd.read_csv(path/'validation.csv').control,
        pd.read_csv(ROOT/'early_533/validation.csv').control,check_exact=True)

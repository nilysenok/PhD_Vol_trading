"""K542. Forward probabilities for observed episodes on each personal calendar."""
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from . import depth538 as depth, krug531_533 as spell
from .krug531_533 import KEY,K,ROOT,day

EXTRA = ('transitions.csv','registry.csv')
FEATURES = ['B','speed','transport','prior_code']


def classify(high):
    # Rows are union dates. Absence and an unknown high-impact flag differ:
    # the latter advances the personal clock even though it cannot vote.
    valid = np.isfinite(high)
    count = valid.sum(1,keepdims=True)-valid.astype(int)
    votes = (high==1).sum(1,keepdims=True)-(high==1)
    group = np.where(count>=2,(2*votes>count).astype(float),np.nan)
    return group


def encode(high,w,group):
    prev = np.r_[np.nan,group[:-1]]
    missing = ~np.isfinite(prev+group+high+w)
    local = (high==1)&(w<0)
    return np.select([missing,(group==1)&(prev==0),group==1,local&(prev==1),local],
                     [5,1,2,3,4],default=0)


def states(x,values):
    ids = pd.Index(sorted(x.ticker.unique()))
    axis = pd.DatetimeIndex(x.date.unique()).sort_values()
    rows,cols = axis.get_indexer(x.date),ids.get_indexer(x.ticker)
    s = pd.Series(values[:,1],index=x.index)
    m = s.groupby(x.ticker).transform(lambda a:a.shift().rolling(22,min_periods=11).median())
    high = np.full((len(axis),17),np.nan)
    high[rows,cols] = s.gt(m).where(m.notna()&s.notna()).astype(float)
    g = classify(high)
    out = np.empty(len(x),dtype=int)
    for i,t in enumerate(ids):
        mask = cols==i
        indices = rows[mask]
        if (np.diff(indices)<=0).any():
            raise ValueError('calendar')
        out[mask] = encode(high[indices,i],values[mask,0],g[indices,i])
    return out


@lru_cache(None)
def prepare(end):
    x,z,values = depth.completed(end)
    x = x.assign(code=states(x,values))
    x['prior_code'] = x.groupby('ticker').code.shift(fill_value=5)
    z = z.merge(x[KEY+['prior_code']],on=KEY,validate='many_to_one')
    labels = x[KEY+['code']].rename(columns={'date':'tp'})
    z = z.merge(labels,on=['ticker','tp'],how='left',validate='many_to_one')
    for h,b in z.groupby('h'):
        shifted = x.groupby('ticker').code.shift(-h)
        expected = b[KEY].merge(x[KEY].assign(test=shifted),on=KEY,how='left')
        np.testing.assert_array_equal(expected.test.to_numpy(),b.code.to_numpy())
    return x,z,None


def matrix(codes,lag):
    counts = np.bincount(codes[:-lag]*6+codes[lag:],minlength=36).reshape(6,6)
    pi = (1+counts.sum(0))/(counts.sum()+6)
    return (counts+22*pi)/(22+counts.sum(1,keepdims=True))


def probability(codes,h):
    ans = np.linalg.matrix_power(matrix(codes,1),h+1)
    np.testing.assert_allclose(ans.sum(1),1.,rtol=0.,atol=2.e-14)
    return ans


def severity(r,codes,target):
    hit = codes==target
    n = hit.sum()
    a = (r.sum()+22)/(len(r)+22)
    low = (r[~hit].sum()+22*a)/(len(r)-n+22)
    high = (r[hit].sum()+22*a)/(n+22)
    return (n+1)/(len(r)+2),low,high,n


def multiplier(p,q,low,high):
    return ((1-p)*low+p*high)/((1-q)*low+q*high)


def fit(data,cut):
    model = day.fit(data,cut)
    x,z,_ = data
    past = z[(z.tp<cut)&~z.drop_train]
    result = {}
    for t,b in x.groupby('ticker'):
        codes = b.code[b.date<cut].to_numpy(dtype=int)
        for h in day.HS:
            g = past[past.h.eq(h)&past.ticker.eq(t)]
            stat = model[h].loc[t,22]
            pars = spell.base_fit(g,stat) if len(g) else (stat,)
            r = g.y.to_numpy()/spell.baseline(g,h,*pars)[1]
            a = (r.sum()+22)/(len(r)+22)
            table = [severity(r,g.code.to_numpy(),target) for target in (1,2,3)]
            result[h,t] = pars,probability(codes,h),a,table,len(r)
    return result


def adjust(q,h,model):
    v = pd.DataFrame(index=q.index,columns=[0,'v0',*K,*[f'd{k}' for k in K]],dtype=float)
    details = []
    for t,g in q.groupby('ticker'):
        pars,probs,a,table,n = model[h,t]
        c = spell.baseline(g,h,*pars)[1]
        d = c*a
        state = g.prior_code.fillna(5).to_numpy(dtype=int)
        v.loc[g.index,0] = c
        v.loc[g.index,'v0'] = c
        for target,k in enumerate(K,1):
            base,low,high,hits = table[target-1]
            mult = multiplier(probs[state,target],base,low,high)
            v.loc[g.index,k] = d*mult
            v.loc[g.index,f'd{k}'] = d
            details.append(dict(h=h,ticker=t,k=k,n=n,events=hits,
                                changed=int((abs(np.log(mult))>1.e-12).sum())))
    return v,details


def transitions(branch):
    year = day.VAL[branch]
    data = prepare(f'{year}-12-31')
    cut = pd.Timestamp(year,1,1)
    model = fit(data,cut)
    x,z,_ = data
    for h,g in z[(z.date>=cut)&(z.tp.dt.year==year)&(z.y>0)].groupby('h'):
        result = adjust(g[KEY+FEATURES],h,model)[0]
        for target,k in enumerate(K,1):
            hit = g.code.eq(target)
            v = pd.DataFrame(index=g.index,columns=['q','p','direct','forecast'],dtype=float)
            base = result[f'd{k}']
            for t,b in g.groupby('ticker'):
                _,probs,_,table,_ = model[h,t]
                code = x.loc[x.date.lt(cut)&x.ticker.eq(t),'code'].to_numpy()
                prior,low,high,_ = table[target-1]
                source = b.prior_code.to_numpy(dtype=int)
                direct = matrix(code,h+1)[source,target]
                v.loc[b.index,'q'] = prior
                v.loc[b.index,'p'] = probs[source,target]
                v.loc[b.index,'direct'] = direct
                v.loc[b.index,'forecast'] = base.loc[b.index]*multiplier(direct,prior,low,high)
            assert np.isfinite(v).all(axis=None)
            alarm = v.p.ge(.2)
            false = alarm&~hit
            ratio = result[k]/base
            diff = (g.y/base)*(1/ratio-1)+np.log(ratio)
            r = g.y/v.forecast
            def brier(p):
                return ((hit.astype(float)-p)**2).mean()
            yield dict(branch=branch,h=h,k=k,n=len(g),events=hit.sum(),dates=g.tp[hit].nunique(),
                q=v.q.mean(),p=v.p.mean(),direct=v.direct.mean(),brier0=brier(v.q),
                brier=brier(v.p),brier_dir=brier(v.direct),
                loss_dir=(r-np.log(r)-1).groupby(g.ticker).mean().mean(),
                alerts=alarm.sum(),false=false.sum(),cost=diff[false].sum()/len(g))


if __name__=='__main__':
    check = '--check' in sys.argv
    depth.stage.preflight()
    day.early(539,sys.modules[__name__],check)
    rows = pd.DataFrame([r for b in ('full','T2019') for r in transitions(b)])
    path = ROOT/'early_539'
    day.save(path/'transitions.csv',rows.to_csv(index=False),check)
    registry = rows[['branch','h','k','loss_dir']].assign(
        period=rows.branch.map({'full':'val2016','T2019':'val2018'}),attempt=1,full=0,test2019=0)
    day.save(path/'registry.csv',registry.to_csv(index=False),check)
    pd.testing.assert_series_equal(pd.read_csv(path/'validation.csv').control,
        pd.read_csv(ROOT/'early_534/validation.csv').control,check_exact=True)

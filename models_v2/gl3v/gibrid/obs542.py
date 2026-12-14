"""K545. Missing observations, terminal age and renewal by other names."""
import sys
import numpy as np
import pandas as pd
from functools import lru_cache
from . import krug531_533 as spell, krug540_542 as stage
from .krug531_533 import flow, KEY, K, ROOT, day

EXTRA = ('support.csv',)
CORE = ['speed','transport','width','rate','others']
SIGNALS = ['unexpected','age','peer']
FEATURES = ['B']+CORE+SIGNALS


def slots(bars,dates):
    time = bars.timestamp
    minute = time.dt.hour*60+time.dt.minute
    ok = bars.volume.gt(0)&np.isfinite(bars[['open','close','high','low']]).all(axis=1)
    ok &= bars.low.gt(0)&bars.open.between(bars.low,bars.high)&bars.close.between(bars.low,bars.high)
    keep = ok&minute.between(600,1100)
    rows = pd.Index(dates).get_indexer(time[keep].dt.normalize())
    col = ((minute[keep]-600)//10).to_numpy()
    a = np.full((len(dates),51),np.nan)
    a[rows[rows>=0],col[rows>=0]] = bars.close[keep].to_numpy()[rows>=0]
    return a


def norm(has,good):
    def prior(a):
        sums = np.vstack([np.zeros((1,a.shape[1])),a.cumsum(0)])
        r = np.arange(len(a))
        return sums[r]-sums[(r-22).clip(0)]
    return (1+prior((~has)&good[:,None]))/(2+prior(good[:,None]))


def paired(active,update,others):
    valid = active[:,1:]&active[:,:-1]
    n = valid.sum(1)
    k = (valid&update).sum(1)
    last = np.where(valid&update,valid.cumsum(1),0).max(1)
    a = n-last
    rate = k/n.clip(min=1)
    p = (valid*others).sum(1)/n.clip(min=1)
    age = (a-(n-k)/(k+1))/n.clip(min=1)
    peer = (valid*(~update)*(others-p[:,None])).sum(1)/n.clip(min=1)
    v = np.column_stack([rate,p,age,peer])
    v[n==0] = np.nan
    return v


def signals(x,grid):
    if x.duplicated(KEY).any() or x.ticker.nunique()!=17 or not x.groupby('ticker').date.is_monotonic_increasing.all():
        raise ValueError('calendar')
    day_id,dates = pd.factorize(x.date,sort=True)
    good = ~x.broken.to_numpy()
    has = np.isfinite(grid)
    changed = has[:,1:]&has[:,:-1]&(grid[:,1:]!=grid[:,:-1])
    own = np.column_stack([np.ones(len(x),bool),has,changed])&good[:,None]
    total = np.zeros((len(dates),own.shape[1]),int)
    np.add.at(total,day_id,own)
    peers = total[day_id]-own
    n = peers[:,0]
    p = peers[:,1:52]/n[:,None].clip(min=1)
    other = peers[:,52:]/n[:,None].clip(min=1)
    active = p>.5
    L = active.sum(1)
    width = (active&~has).sum(1)/L.clip(min=1)
    m = np.empty_like(p)
    for ids in x.groupby('ticker').indices.values():
        m[ids] = norm(has[ids],good[ids])
    s = (active*p*((~has)-m)).sum(1)/L.clip(min=1)
    rate,level,age,peer = paired(active,changed,other).T
    out = np.column_stack([width,rate,level,s,age,peer])
    out[(n<12)|(L==0)|~good] = np.nan
    return pd.DataFrame(out,columns=CORE[2:]+SIGNALS,index=x.index)


@lru_cache(None)
def prepare(end):
    x,z = spell.checked(end)
    ref = pd.read_csv(ROOT/'g006/personal/INPUT_AUDIT.csv')
    ref = ref[ref.source_id=='S02'].set_index(['block','ticker'])
    sha = pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker'])
    grid = np.empty((len(x),51))
    for t,b in x.groupby('ticker'):
        bars = flow.read(t,end,ref)
        if day.audit.digest(bars)!=sha.loc[(end,t),'sha256']:
            raise ValueError('source changed')
        grid[b.index] = slots(bars,b.date)
    s = signals(x,grid)
    v = x.join(s.groupby(x.ticker).shift())
    return v,z.merge(v[KEY+CORE[2:]+SIGNALS],on=KEY,validate='many_to_one'),s


def fit(data,cut):
    model = day.fit(data,cut)
    z = data[1]
    result = {}
    for (h,t),g in z[(z.tp<cut)&~z.drop_train].groupby(['h','ticker']):
        p = spell.base_fit(g,model[h].loc[t,22])
        r = g.y.to_numpy()/spell.baseline(g,h,*p)[1]
        w = g[CORE].to_numpy()
        width = spell.estimate(w[:,:2],w[:,2],r)
        r *= np.exp(-spell.predict(w[:,:2],w[:,2],width)[0])
        result[h,t] = p,width,[spell.estimate(w[:,:j],g[m].to_numpy(),r)
                               for j,m in enumerate(SIGNALS,3)]
    return model,result


def adjust(q,h,model):
    stat,params = model
    v = pd.DataFrame(index=q.index,columns=[0,'v0',*K,*[f'd{k}' for k in K]],dtype=float)
    details = []
    for t,g in q.groupby('ticker'):
        w = g[CORE].to_numpy()
        if (h,t) in params:
            p,width,par = params[h,t]
        else:
            p = (stat[h].loc[t,22],)
            width = spell.estimate(w[:0,:2],w[:0,0],w[:0,0])
            par = [spell.estimate(w[:0,:j],w[:0,0],w[:0,0]) for j in (3,4,5)]
        c = spell.baseline(g,h,*p)[1]
        d = c*np.exp(spell.predict(w[:,:2],w[:,2],width)[0])
        v.loc[g.index,0] = c
        v.loc[g.index,'v0'] = c
        for j,(k,m,theta) in enumerate(zip(K,SIGNALS,par),3):
            shift,info = spell.predict(w[:,:j],g[m].to_numpy(),theta)
            v.loc[g.index,k] = d*np.exp(shift)
            v.loc[g.index,f'd{k}'] = d
            details.append(dict(h=h,ticker=t,k=k,beta=width[3],**info))
    return v,details


def support(branch):
    year = day.VAL[branch]
    x,_,s = prepare(f'{year}-12-31')
    for t,b in x[x.date.dt.year==year].groupby('ticker'):
        u = s.loc[b.index]
        yield dict(branch=branch,ticker=t,n=len(u),known=u.width.count(),
            missing=u.width.gt(0).sum(),paired=u.age.count(),age=u.age.abs().gt(1e-12).sum(),
            peer=u.peer.abs().gt(1e-12).sum())


if __name__=='__main__':
    check = '--check' in sys.argv
    stage.preflight()
    day.early(542,sys.modules[__name__],check)
    path = ROOT/'early_542'
    rows = pd.DataFrame([r for b in ('full','T2019') for r in support(b)])
    day.save(path/'support.csv',rows.to_csv(index=False),check)
    pd.testing.assert_series_equal(pd.read_csv(path/'validation.csv').control,
        pd.read_csv(ROOT/'early_534/validation.csv').control,check_exact=True)

"""K544. Delayed response across the observation boundary, not a calendar label."""
from functools import lru_cache
import sys
import numpy as np
import pandas as pd

from . import krug531_533 as spell, krug540_542 as stage
from .krug531_533 import flow, KEY, K, ROOT, day

EXTRA = ('support.csv','placebo.csv')
COMMON = ['speed','transport','width','flat_rate','return_rate','energy','response','freq','last_hit']
PRIMARY = ['edge','own','repeat']
CONTROL = ['R','negative','peers','skip']
SIGNALS = PRIMARY+CONTROL
FEATURES = ['B']+COMMON+SIGNALS


def edges(bars,dates):
    time = bars.timestamp
    minute = time.dt.hour*60+time.dt.minute
    ok = bars.volume.gt(0)&np.isfinite(bars[['open','close','high','low']]).all(axis=1)
    ok &= bars.low.gt(0)&bars.open.between(bars.low,bars.high)&bars.close.between(bars.low,bars.high)
    def slot(m):
        return bars[ok&minute.eq(m)].set_index(time[ok&minute.eq(m)].dt.normalize()).reindex(dates)
    start,end = slot(600),slot(1100)
    return np.column_stack((start.open,end.open,end.close,end.high,end.low))


def impulses(x,grid):
    # Work in union dates only to match neighbours. Lags use personal rows.
    dates = pd.Index(x.date.unique()).sort_values()
    tickers = pd.Index(sorted(x.ticker.unique()))
    row,col = dates.get_indexer(x.date),tickers.get_indexer(x.ticker)
    if np.any(row<0) or np.any(col<0):
        raise ValueError("unmatched dates")
    if len(tickers)!=17 or x.duplicated(KEY).any() or not x.groupby('ticker').date.is_monotonic_increasing.all():
        raise ValueError('calendar')
    bars = grid.copy()
    bars[x.broken.to_numpy()] = np.nan
    op,lo,cl,hi,lw = bars.T
    gap = np.log(pd.Series(op).groupby(col).shift(-1).to_numpy()/cl)
    next_date = pd.Series(row).groupby(col).shift(-1).to_numpy()
    body = np.log(cl/lo)
    def wide(v):
        a = np.full((len(dates),17),np.nan)
        a[row,col] = v
        return a
    peers = wide(body)[row,:]
    donor = np.isfinite(peers)&(np.arange(17)!=col[:,None])
    n = donor.sum(1)
    scale = np.sqrt(x.B.to_numpy())
    valid = (n>=12)&np.isfinite(body)&np.isfinite(scale)&(scale>0)
    move = np.where(donor,peers,0.).sum(1)/n.clip(min=1)
    X = np.divide(move,scale,out=np.full(len(x),np.nan),where=valid)
    G = wide(gap)[row,:]
    same = wide(next_date)[row,:]==next_date[:,None]
    usable = valid&np.isfinite(gap)&(~donor|(same&np.isfinite(G))).all(1)
    net = gap-np.where(donor,G,0.).sum(1)/n.clip(min=1)
    g = np.divide(net,scale,out=np.full(len(x),np.nan),where=usable)
    flat,returned = hi==lw,(lo==cl)&(hi>lw)
    def end(v):
        return pd.Series(np.where(usable,v,np.nan)).groupby(col).shift().to_numpy()
    j = end(flat&(X*g>0))
    num,den = end(flat*X*g),end(flat*X**2)
    def running(v):
        return pd.Series(np.nan_to_num(v)).groupby(col).cumsum().to_numpy()
    # Peer slopes are right-continuous after the close of e. Query strictly before d.
    closed = running(num)/(17+running(den))
    slopes = pd.DataFrame(wide(closed)).ffill().shift().fillna(0.).to_numpy()
    beta = slopes[row,col]
    positive = slopes[row,:].clip(min=0)**2/(1+slopes[row,:]**2)
    positive[np.arange(len(x)),col] = 0.
    return pd.DataFrame(dict(X=X,F=flat,R=returned,J=j,beta=beta,other=positive.sum(1)/16))


def pattern(j,lag,q):
    prev = j.shift(lag)
    def chance(a):
        use = prev.eq(a)&j.notna()
        return (j.where(use,0.).cumsum()+17*q)/(use.cumsum()+17)
    return j*(chance(1)-chance(0))


def personal(v):
    ok = v.X.notna()
    n = ok.rolling(22,min_periods=1).sum()
    def mean(a):
        return a.where(ok).rolling(22,min_periods=1).mean()
    q = (1+v.J.fillna(0.).cumsum())/(2+v.J.notna().cumsum())
    u = v.X**2/(1+v.X**2)
    a = v.F*u
    b = v.beta
    out = pd.DataFrame(dict(width=n/22,flat_rate=mean(v.F).fillna(0.),
        return_rate=mean(v.R).fillna(0.),energy=mean(u).fillna(0.),
        response=mean(b/np.sqrt(1+b*b)).fillna(0.),freq=q,last_hit=v.J.fillna(q),
        edge=mean(a),own=mean(a*b.clip(lower=0)**2/(1+b*b)),repeat=pattern(v.J,1,q),
        R=mean(v.R*u),negative=mean(a*b.clip(upper=0)**2/(1+b*b)),
        peers=mean(a*v.other),skip=pattern(v.J,2,q)))
    return out


def attach(x,grid):
    v = impulses(x,grid)
    out = pd.concat([personal(v.loc[g.index]).shift() for _,g in x.groupby('ticker')])
    return x.join(out),v


@lru_cache(None)
def prepare(end):
    x,z = spell.checked(end)
    ref = pd.read_csv(ROOT/'g006/personal/INPUT_AUDIT.csv')
    ref = ref[ref.source_id=='S02'].set_index(['block','ticker'])
    sha = pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker'])
    grid = np.empty((len(x),5))
    for t,b in x.groupby('ticker'):
        bars = flow.read(t,end,ref)
        if day.audit.digest(bars)!=sha.loc[(end,t),'sha256']:
            raise ValueError('source changed')
        grid[b.index] = edges(bars,b.date)
    x,v = attach(x,grid)
    return x,z.merge(x[KEY+FEATURES[3:]],on=KEY,validate='many_to_one'),v


def design(g,m):
    w = g[COMMON].to_numpy()
    if m in ('own','negative','peers'):
        w = np.column_stack((w,g.edge.fillna(0.).to_numpy()))
    return w


def fit(data,cut,extra=False):
    model = day.fit(data,cut)
    z = data[1]
    result = {}
    for (h,t),g in z[(z.tp<cut)&~z.drop_train].groupby(['h','ticker']):
        p = spell.base_fit(g,model[h].loc[t,22])
        r = g.y.to_numpy()/spell.baseline(g,h,*p)[1]
        w = g[COMMON[:3]].to_numpy()
        width = spell.estimate(w[:,:2],w[:,2],r)
        r *= np.exp(-spell.predict(w[:,:2],w[:,2],width)[0])
        variants = SIGNALS if extra else PRIMARY
        result[h,t] = p,width,{m:spell.estimate(design(g,m),g[m].to_numpy(),r) for m in variants}
    return model,result


def adjust(q,h,model,extra=False):
    stat,params = model
    v = pd.DataFrame(index=q.index,columns=[0,'v0',*K,*[f'd{k}' for k in K]],dtype=float)
    details = []
    for t,g in q.groupby('ticker'):
        w = g[COMMON[:3]].to_numpy()
        if (h,t) in params:
            p,width,par = params[h,t]
        else:
            p = (stat[h].loc[t,22],)
            width = spell.estimate(w[:0,:2],w[:0,0],w[:0,0])
            par = {m:spell.estimate(design(g,m)[:0],w[:0,0],w[:0,0]) for m in SIGNALS}
        c = spell.baseline(g,h,*p)[1]
        d = c*np.exp(spell.predict(w[:,:2],w[:,2],width)[0])
        v.loc[g.index,0] = c
        v.loc[g.index,'v0'] = c
        for k,m in zip(K,PRIMARY):
            shift,info = spell.predict(design(g,m),g[m].to_numpy(),par[m])
            v.loc[g.index,k] = d*np.exp(shift)
            v.loc[g.index,f'd{k}'] = d
            details.append(dict(h=h,ticker=t,k=k,beta=width[3],**info))
        if extra:
            for m in CONTROL:
                shift = spell.predict(design(g,m),g[m].to_numpy(),par[m])[0]
                v.loc[g.index,m] = d*np.exp(shift)
    return v,details


def controls(branch):
    year = day.VAL[branch]
    data = prepare(f'{year}-12-31')
    cut = pd.Timestamp(year,1,1)
    model = fit(data,cut,True)
    x,z,v = data
    for t,b in x[x.date.dt.year==year].groupby('ticker'):
        u = v.loc[b.index]
        known = u.X.notna()
        yield 'support',dict(branch=branch,ticker=t,n=len(u),valid=known.sum(),
            flat=u.F[known].sum(),returned=u.R[known].sum(),pairs=u.J.count(),events=int(u.J.sum()))
    for h,g in z[(z.date>=cut)&(z.tp.dt.year==year)&(z.y>0)].groupby('h'):
        out = adjust(g,h,model,True)[0]
        def ql(s):
            r = g.y/s
            return (r-np.log(r)-1).groupby(g.ticker).mean()
        for k,variants in zip(K,[['R'],['negative','peers'],['skip']]):
            for name in ['D',*variants]:
                f = out[f'd{k}' if name=='D' else name]
                scores = day.decompose(g,f)
                yield 'placebo',dict(branch=branch,h=h,k=k,variant=name,n=len(g),
                    model=scores['total'],personal=scores['personal'],names=(ql(out[k])<ql(f)).sum())


if __name__=='__main__':
    check = '--check' in sys.argv
    stage.preflight()
    day.early(541,sys.modules[__name__],check)
    path = ROOT/'early_541'
    results = [r for b in ('full','T2019') for r in controls(b)]
    for name in ['support','placebo']:
        df = pd.DataFrame([r for key,r in results if key==name])
        day.save(path/f'{name}.csv',df.to_csv(index=False),check)
    pd.testing.assert_series_equal(pd.read_csv(path/'validation.csv').control,
        pd.read_csv(ROOT/'early_534/validation.csv').control,check_exact=True)

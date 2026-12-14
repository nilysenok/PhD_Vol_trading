"""K535. Time of participation, signed signals from strictly completed days."""
from functools import lru_cache
import sys

EXTRA = ("support.csv",)
import numpy as np
import pandas as pd
from . import krug531_533 as spell
from .krug531_533 import flow,day,KEY,K,ROOT

SIGNALS = ['peer_direction','lead','alignment']
FEATURES = ['B','speed','transport','width']+SIGNALS


def signed(v):
    prev = np.vstack((np.full((1,51),np.nan),v[:-1]))
    ok = np.isfinite(v)&np.isfinite(prev)
    va,vb = np.where(ok,v,0.),np.where(ok,prev,0.)
    valid = (ok.sum(1)>=24)&(va.sum(1)>0)&(vb.sum(1)>0)
    g = np.cumsum(flow.ratio(va)-flow.ratio(vb),axis=1)[:,:-1]
    g[~valid] = np.nan
    return np.vstack((np.full((1,50),np.nan),g[:-1]))


def vectors(bars,dates):
    minute = bars.timestamp.dt.hour*60+bars.timestamp.dt.minute
    ix = minute.between(600,1100)
    volume = bars.close*bars.volume
    row = pd.Index(dates).get_indexer(bars.timestamp[ix].dt.normalize())
    col = ((minute[ix]-600)//10).to_numpy()
    keep = row>=0
    grid = np.full((len(dates),51),np.nan)
    grid[row[keep],col[keep]] = volume[ix].to_numpy()[keep]
    return signed(grid)


def network(z,a,consecutive):
    # Dimensions: matched origin, instrument, time within preceding session.
    mean = z.mean(2)
    peer = (mean.sum(1,keepdims=True)-mean)/16
    width = (a.sum(1,keepdims=True)-a)/16
    profile = (z.sum(1,keepdims=True)-z)/16
    alignment = (z*profile).mean(2)/50
    # i is recipient. Its own diagonal is absent from both numerator and norm.
    diff = mean[:,None,:]-peer[:,:,None]
    diag = np.arange(17)
    diff[:,diag,diag] = 0.
    lag = np.zeros_like(diff)
    lag[1:] = np.where(consecutive[1:,None,None],diff[:-1],0.)
    weights = np.cumsum(lag*(mean-peer)[:,:,None],axis=0)/(22+np.cumsum(lag**2,axis=0))
    lead = (weights*diff).sum(2)/(1+abs(weights).sum(2))
    return np.stack((width,peer,lead,alignment),axis=2)


def match(x,g):
    m = np.abs(g).mean(1)
    np.testing.assert_allclose(m,x.transport,rtol=1.e-13,atol=1.e-14)
    z = np.divide(g,m[:,None],out=np.zeros_like(g),where=m[:,None]>1.e-12)
    by = x.groupby('ticker')
    a = by.transport.transform(spell.shifted_state)
    keys = x[['date']].assign(d=by.date.shift(),e=by.date.shift(2))
    idx = pd.MultiIndex.from_frame(keys)
    keep = a.notna()&keys.notna().all(axis=1)
    layout = pd.DataFrame({'row':np.arange(len(x)),'ticker':x.ticker.to_numpy()},index=idx)
    good = layout[keep.to_numpy()].set_index('ticker',append=True).row.unstack()
    out = np.full((len(x),4),np.nan)
    if good.shape[1]==17:
        full = good.dropna().sort_index()
        ids = full.to_numpy(dtype=int)
        dates = full.index.get_level_values('date')
        if not dates.is_unique:
            raise ValueError('duplicate calendar')
        consecutive = dates.get_indexer(full.index.get_level_values('d'))==np.arange(len(ids))-1
        if len(ids):
            consecutive[0] = False
            out[ids] = network(z[ids],a.to_numpy()[ids],consecutive)
    return out


@lru_cache(None)
def prepare(end):
    x,z = spell.checked(end)
    ref = pd.read_csv(ROOT/'g006/personal/INPUT_AUDIT.csv')
    ref = ref[ref.source_id=='S02'].set_index(['block','ticker'])
    manifest = pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker'])
    g = np.empty((len(x),50))
    for t,b in x.groupby('ticker'):
        bars = flow.read(t,end,ref)
        if day.audit.digest(bars)!=manifest.loc[(end,t),'sha256']:
            raise ValueError('input changed')
        g[b.index] = vectors(bars,b.date)
    x = x.copy()
    x[FEATURES[3:]] = match(x,g)
    return x,z.merge(x[KEY+FEATURES[3:]],on=KEY,validate='many_to_one'),None


def fit(data,cut):
    model = day.fit(data,cut)
    z = data[1]
    result = {}
    for (h,t),g in z[(z.tp<cut)&~z.drop_train].groupby(['h','ticker']):
        p = spell.base_fit(g,model[h].loc[t,22])
        r = g.y.to_numpy()/spell.baseline(g,h,*p)[1]
        w = g[FEATURES[1:4]].to_numpy()
        width = spell.estimate(w[:,:2],w[:,2],r)
        r *= np.exp(-spell.predict(w[:,:2],w[:,2],width)[0])
        result[h,t] = p,width,[spell.estimate(w,g[m].to_numpy(),r) for m in SIGNALS]
    return model,result


def adjust(q,h,model):
    stat,params = model
    v = pd.DataFrame(index=q.index,columns=[0,'v0',*K,*[f'd{k}' for k in K]],dtype=float)
    details = []
    for t,g in q.groupby('ticker'):
        w = g[FEATURES[1:4]].to_numpy()
        if (h,t) in params:
            p,width,par = params[h,t]
        else:
            p = (stat[h].loc[t,22],)
            width = spell.estimate(w[:0,:2],w[:0,0],w[:0,0])
            par = [spell.estimate(w[:0],w[:0,0],w[:0,0])]*3
        c = spell.baseline(g,h,*p)[1]
        d = c*np.exp(spell.predict(w[:,:2],w[:,2],width)[0])
        v.loc[g.index,0] = c
        v.loc[g.index,'v0'] = c
        for k,m,theta in zip(K,SIGNALS,par):
            shift,info = spell.predict(w,g[m].to_numpy(),theta)
            v.loc[g.index,k] = d*np.exp(shift)
            v.loc[g.index,f'd{k}'] = d
            details.append(dict(h=h,ticker=t,k=k,beta=width[3],**info))
    return v,details


def support(year):
    x = prepare(f'{year}-12-31')[0]
    by = x.groupby('ticker')
    tmp = x[['date']].assign(d=by.date.shift(),e=by.date.shift(2),
           m=x.transport.notna(),a=by.transport.transform(spell.shifted_state).notna(),
           available=x.width.notna())
    y = tmp[tmp.date.dt.year==year]
    g = y.groupby(['date','d','e']).agg(rows=('date','size'),m=('m','sum'),
                                         a=('a','sum'),ready=('available','sum'))
    assert g.a.eq(17).equals(g.ready.eq(17))
    return dict(year=year,dates=y.date.nunique(),common=int(g.rows.eq(17).sum()),
                m=int(g.m.eq(17).sum()),a=int(g.a.eq(17).sum()))


if __name__=='__main__':
    spell.preflight()
    day.early(532,sys.modules[__name__],'--check' in sys.argv)

    day.save(ROOT/'early_532/support.csv',pd.DataFrame([support(y) for y in (2016,2018)]).to_csv(index=False),'--check' in sys.argv)

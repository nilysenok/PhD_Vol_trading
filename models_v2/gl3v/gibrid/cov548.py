"""K551. Equal-session opening share, size covariance and synchrony."""
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from . import krug546_548 as order
from .krug546_548 import day, mix, K, ROOT, spell

PROFILE = ['market','usual','size_phase']
FEATURES = ['B',*mix.edge.COMMON[:3],*PROFILE]


def contrasts(x):
    groups = list(x.groupby('ticker'))
    if len(groups)!=17:
        raise ValueError('incomplete panel')
    history = []
    for _,g in groups:
        if not g.date.is_monotonic_increasing or g.date.duplicated().any():
            raise ValueError('date order')
        y = g.rv.where(g.rv.gt(0)&~g.broken)
        q = g.boundary/y
        e = q.rolling(5).mean()-q.shift(5).rolling(17).mean()
        pos = np.searchsorted(g.date.to_numpy(),x.date.to_numpy(),side='left')
        history.append(np.r_[np.nan,e.to_numpy()][pos])
    history = np.array(history)
    out = pd.DataFrame(index=x.index,columns=PROFILE[1:],dtype=float)
    for i,(_,g) in enumerate(groups):
        u = history[:,x.index.get_indexer(g.index)]
        other = u[np.arange(17)!=i].mean(0)
        personal = u[i]-other
        out.loc[g.index,'usual'] = personal
        out.loc[g.index,'size_phase'] = g.personal.to_numpy()-personal
    return out


@lru_cache(None)
def prepare(end):
    x,z,_ = mix.prepare(end)
    x = x.join(contrasts(x))
    np.testing.assert_allclose(x.usual+x.size_phase,x.personal,atol=1.e-14,rtol=1.e-12)
    z = z.merge(x[mix.KEY+PROFILE[1:]],on=mix.KEY,how='left',validate='many_to_one')
    return x,z,None


def profile(g):
    a = g[PROFILE].to_numpy()
    ok = np.isfinite(a).all(1)
    return ok,a[ok]


def terms(x):
    m,e,l = x.T
    return ((x[:,:1],e),(x[:,:2],l),(x,m*e))


def estimate(w,r):
    norm = order.stats(w)
    x = order.transform(w,norm)
    delta = mix.solve(x[:,0],r)
    y = r/np.exp(delta*x[:,0])
    fits = []
    for control,s in terms(x):
        proj = mix.scale.project(control,s)
        v = mix.scale.normalize(control,s,*proj)
        fits.append((proj,mix.solve(v,y)))
    return len(w),norm,delta,fits


def fit(data,cut):
    model = day.fit(data,cut)
    train = data[1]
    train = train[(train.tp<cut)&~train.drop_train]
    if not (train.tp>train.date).all() or train.duplicated(['ticker','h','tp']).any():
        raise ValueError('training calendar')
    result = {}
    for (h,t),g in train.groupby(['h','ticker']):
        p,width,d = order.controls(g,h,model[h].loc[t,22])
        ok,w = profile(g)
        result[h,t] = p,width,estimate(w,g.y.to_numpy()[ok]/d[ok])
    return model,result


def adjust(q,h,model):
    stat,result = model
    out = pd.DataFrame(index=q.index,columns=[0,'v0',*K,*[f'd{k}' for k in K]],dtype=float)
    rows = []
    for t,g in q.groupby('ticker'):
        ok,w = profile(g)
        if (h,t) in result:
            p,width,params = result[h,t]
        else:
            p = (stat[h].loc[t,22],)
            width = spell.estimate(w[:0,:2],w[:0,0],w[:0,0])
            params = estimate(w[:0],np.zeros(0))
        c,d = mix.baseline(g,h,p,width)
        out.loc[g.index,0] = c
        out.loc[g.index,'v0'] = d
        n,norm,delta,fits = params
        x = order.transform(w,norm)
        u = d.copy()
        u[ok] *= np.exp(delta*x[:,0])
        for k,(proj,gamma),(control,s) in zip(K,fits,terms(x)):
            v = u.copy()
            v[ok] *= np.exp(gamma*mix.scale.normalize(control,s,*proj))
            out.loc[g.index,k] = v
            out.loc[g.index,f'd{k}'] = u
            rows.append(dict(h=h,ticker=t,k=k,n=n,available=int(ok.sum()),
                             changed=int((abs(np.log(v[ok]/u[ok]))>1.e-12).sum()),
                             delta=delta,gamma=gamma))
    return out,rows


if __name__=='__main__':
    order.preflight()
    day.early(548,sys.modules[__name__],'--check' in sys.argv)
    cols = ['branch','block','h','k','n','control','v0']
    early = [pd.read_csv(ROOT/f'early_{n}/validation.csv',float_precision='round_trip')[cols]
             for n in (546,548)]
    pd.testing.assert_frame_equal(*early,check_exact=True)

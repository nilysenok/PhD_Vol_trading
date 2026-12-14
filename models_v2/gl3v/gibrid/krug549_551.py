"""K552. Predict relative loss from additions to and removals from the RV window."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd

from . import krug546_548 as order
from .krug546_548 import day, mix, K, ROOT, spell, warmup, execute

KEY = mix.KEY
PROFILE = ['week','incoming','change22','center22','dominates','excess22','other22']
FEATURES = ['B',*mix.edge.COMMON[:3],*PROFILE]
TOL = 1.e-12


def preflight():
    order.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_arrival549.py','tests/gl3v_gibrid/test_assign550.py','tests/gl3v_gibrid/test_timing551.py'],check=True)


def incoming(d,o,m):
    p = d+o+2*m
    u = (d-o)/p
    v = (d+o-2*m)/p
    z = np.sign(d-m)*np.maximum(0.,abs(d-m)-abs(o-m))/p
    u,v,z = [np.where(abs(w)<=TOL,0.,w) for w in (u,v,z)]
    return np.column_stack((u,v,np.sign(u)*np.sign(v),z))


def contrasts(x):
    groups = list(x.groupby('ticker'))
    if len(groups)!=17 or not x.index.is_unique:
        raise ValueError('panel')
    out = pd.DataFrame(index=x.index,columns=PROFILE,dtype=float)
    peer = []
    for _,g in groups:
        if not g.date.is_monotonic_increasing or g.date.duplicated().any():
            raise ValueError('dates')
        y = g.rv.where(g.rv.gt(0)&np.isfinite(g.rv)&~g.broken)
        m = y.shift().rolling(21).mean()
        signal = incoming(y.to_numpy(),y.shift(22).to_numpy(),m.to_numpy())
        now = np.column_stack((y.rolling(5).mean(),y,signal))
        out.loc[g.index,PROFILE[:-1]] = np.vstack((np.full(now.shape[1],np.nan),now[:-1]))
        pos = np.searchsorted(g.date.to_numpy(),x.date.to_numpy(),side='left')
        peer.append(np.r_[np.nan,signal[:,-1]][pos])
    peer = np.array(peer)
    for i,(_,g) in enumerate(groups):
        out.loc[g.index,'other22'] = peer[np.arange(17)!=i][:,x.index.get_indexer(g.index)].mean(0)
    return out


@lru_cache(None)
def prepare(end):
    x,z,_ = mix.prepare(end)
    x = x.join(contrasts(x))
    z = z.merge(x[KEY+PROFILE],on=KEY,how='left',validate='many_to_one')
    return x,z,None


def profile(g):
    a = g[['B',*PROFILE]].to_numpy()
    valid = np.isfinite(a).all(1)&(a[:,:3]>0).all(1)
    return valid,a[valid,:3],a[valid,3:]


def relative_loss(f,y):
    if not ((np.isfinite(f)&(f>0)).all() and (np.isfinite(y)&(y>=0)).all()):
        raise ValueError('loss inputs')
    return y[:,None]*(1/f-1/f[:,[0]])+np.log(f/f[:,[0]])


def choose(r):
    if not np.isfinite(r).all():
        raise ValueError('action scores')
    return np.argmax(r-r.min(axis=-1,keepdims=True)<=TOL,axis=-1)


def designs(w):
    return w[:,:2],w[:,:3],w[:,[0,1,3]],w[:,[0,1,3,4]]


def ridge(w,r):
    stats = order.stats(w)
    t = order.transform(w,stats)
    mu = t.mean(0)
    q = t-mu
    gram = np.einsum('ni,nj->ij',q,q)+22*np.eye(q.shape[1])
    rhs = np.einsum('ni,nj->ij',q,r-r.mean(0))
    return stats,mu,np.linalg.solve(gram,rhs)


def predict(w,fit):
    stats,mu,b = fit
    return np.einsum('ij,jk->ik',order.transform(w,stats)-mu,b)


def stages(g,cut):
    valid,x,w = profile(g)
    split = cut-pd.Timedelta(days=126)
    t = g.tp.to_numpy()[valid]
    d = g.date.to_numpy()[valid]
    if not ((t<cut)&(t>d)).all():
        raise ValueError('immature targets')
    a,s = t<split,d>=split
    y = g.y.to_numpy()[valid]
    c = (22+(y[a,None]/x[a]).sum(0))/(22+a.sum())
    return int(a.sum()),int(s.sum()),c,x[s]*c,w[s],y[s]


def estimate(g,cut):
    na,ns,c,f,w,y = stages(g,cut)
    if min(na,ns)<22:
        return na,ns,None
    r = relative_loss(f,y)
    return na,ns,(c,r.mean(0),[ridge(z,r) for z in designs(w)])


def actions(w,avg,fits):
    ids = np.column_stack([choose(avg+predict(z,p)) for z,p in zip(designs(w),fits)])
    neutral = w[:,2]==0
    ids[neutral,1] = ids[neutral,0]
    return ids


def mature(data,cut):
    train = data[1]
    train = train[(train.tp<cut)&~train.drop_train]
    if not (train.tp>train.date).all() or train.duplicated(['ticker','h','tp']).any():
        raise ValueError('training calendar')
    return train


def fit(data,cut):
    stat,result = day.fit(data,cut),{}
    for (h,t),g in mature(data,cut).groupby(['h','ticker']):
        p,width,_ = order.controls(g,h,stat[h].loc[t,22])
        result[h,t] = p,width,estimate(g,cut)
    return stat,result


def fallback(g,h,t,stat,result,empty):
    if (h,t) not in result:
        return spell.baseline(g,h,stat[h].loc[t,22])[1],empty
    p,width,params = result[h,t]
    return mix.baseline(g,h,p,width)[1],params


def frame(q):
    return pd.DataFrame(index=q.index,columns=[0,'v0',*K,*[f'd{k}' for k in K]],dtype=float)


def adjust(q,h,model):
    stat,result = model
    out,rows = frame(q),[]
    for t,g in q.groupby('ticker'):
        d,(na,ns,params) = fallback(g,h,t,stat,result,(0,0,None))
        ok,x,w = profile(g)
        out.loc[g.index] = np.repeat(d[:,None],len(out.columns),axis=1)
        ids = np.empty((0,4),dtype=int)
        if params is not None and ok.any():
            c,avg,fits = params
            f = x*c
            ids = actions(w,avg,fits)
            idx = g.index[ok]
            out.loc[idx,'v0'] = f[:,choose(avg)]
            sel = np.take_along_axis(f,ids,axis=1)
            for j,k in enumerate(K):
                out.loc[idx,k] = sel[:,j+1]
                out.loc[idx,f'd{k}'] = sel[:,0]
        for j,k in enumerate(K):
            a = ids[:,j+1]
            rows.append(dict(h=h,ticker=t,k=k,n_a=na,n_s=ns,available=len(a),
                changed=int((a!=ids[:,0]).sum()),short=int((a==1).sum()),day=int((a==2).sum())))
    return out,rows


if __name__=='__main__':
    preflight()
    day.early(549,sys.modules[__name__],'--check' in sys.argv)
    prev = pd.read_csv(ROOT/'early_548/validation.csv',float_precision='round_trip')
    got = pd.read_csv(ROOT/'early_549/validation.csv',float_precision='round_trip')
    np.testing.assert_array_equal(prev.v0,got.control)

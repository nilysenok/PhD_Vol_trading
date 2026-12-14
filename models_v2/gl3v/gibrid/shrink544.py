"""K547. Pool by maturity date, with an excluded recipient and unit episode weights."""
import math
import sys
import numpy as np
import pandas as pd

from . import krug543_545 as scale
from .krug543_545 import prepare, FEATURES, day, K, ROOT, spell, edge
from .precision541 import difference

EXTRA = ('transfer.csv',)


def centered(v, r, w, m):
    active = (v != 0) & (w > 0)
    if not active.any():
        return m
    x = v[active]
    a = w[active]*x
    b = a*r[active]
    def grad(g):
        return (a-b*np.exp(-g*x)).sum()+22*(g-m)
    if grad(-1.) >= 0:
        return -1.
    if grad(1.) <= 0:
        return 1.
    lo, hi = -1., 1.
    for _ in range(54):
        g = (lo+hi)*.5
        if grad(g)>0:
            hi = g
        else:
            lo = g
    return (lo+hi)*.5


def donor_rows(r, recipient, similarity):
    # Axes are target day, horizon, stock. Only complete donor paths count.
    valid = np.isfinite(r).all(axis=1)
    valid[:,recipient] = False
    mass = valid*similarity
    total = mass.sum(axis=1,keepdims=True)
    weight = mass/np.where(total>0,total,1.)
    clean = np.where(valid[:,None,:],r,0.)
    mean = np.einsum('thi,ti->th',clean,weight)
    take = (valid.sum(axis=1)>=2)&(mean>0).all(axis=1)
    return take, clean[take]/mean[take,:,None], weight[take,None,:]/r.shape[1]


def prior(r,v,i,b):
    take,y,wt = donor_rows(r,i,b)
    count = int(take.sum())
    if count<22:
        return count,0.
    return count,centered(np.nan_to_num(v[take]),y,np.broadcast_to(wt,y.shape),0.)


def priors(r,v,profiles):
    ans = {}
    uniform = np.ones(r.shape[2])
    for i in range(len(uniform)):
        joint = prior(r,v,i,uniform)
        for a in range(r.shape[1]):
            p = profiles[a]
            b = np.sqrt(p*p[i]).sum(1)
            rx,vx = r[:,a:a+1],v[:,a:a+1]
            ans[a,i] = prior(rx,vx,i,uniform),prior(rx,vx,i,b),joint
    return ans


def history(g,h,stat):
    p = spell.base_fit(g,stat) if len(g) else (stat,)
    c = spell.baseline(g,h,*p)[1]
    w = g[edge.COMMON].to_numpy()
    width = spell.estimate(w[:,:2],w[:,2],g.y.to_numpy()/c)
    d = c*np.exp(spell.predict(w[:,:2],w[:,2],width)[0])
    r = g.y.to_numpy()/d
    s = g.edge.to_numpy()
    ok = np.isfinite(r)&np.isfinite(w).all(1)&np.isfinite(s)
    r,s,w = r[ok],s[ok],w[ok]
    episodes = g.episode[ok]
    categories = np.where(w[:,2]<1,0,1+episodes.notna().to_numpy(dtype=int))
    profile = (1+np.bincount(categories,minlength=3))/(3+len(r))
    projection,sigma = scale.project(w,s)
    v = scale.normalize(w,s,projection,sigma if len(r)>=22 else 0.)
    weights = episodes.groupby(episodes).transform('size').rdiv(1.).fillna(0.).to_numpy()
    info = (p,width,projection,sigma,len(r),episodes.nunique())
    return g.tp[ok],profile,r,v,weights,info


def fit(data,cut):
    model = day.fit(data,cut)
    z = data[1]
    train = z[(z.tp<cut)&~z.drop_train]
    if train.duplicated(['h','tp','ticker']).any() or (train.date>=train.tp).any():
        raise ValueError('invalid maturity')
    names = model[day.HS[0]].index
    dates = pd.Index(train.tp.unique()).sort_values()
    shape = len(day.HS),len(names)
    R = np.full((len(dates),*shape),np.nan)
    V = np.zeros_like(R)
    profiles = np.empty((*shape,3))
    tasks = {}
    by = train.groupby(['h','ticker'])
    for a,h in enumerate(day.HS):
        for i,t in enumerate(names):
            g = by.get_group((h,t)) if (h,t) in by.indices else train.iloc[:0]
            tp,profile,r,v,w,info = history(g,h,model[h].loc[t,22])
            row = dates.get_indexer(tp)
            profiles[a,i] = profile
            R[row,a,i],V[row,a,i] = r,v
            tasks[h,t] = a,i,info,v,r,w
    centers = priors(R,V,profiles)
    out = {}
    for key,(a,i,info,v,r,w) in tasks.items():
        enough = info[4]>=22 and info[3]>0
        coefs = [(days,m,centered(v,r,w,m) if enough else 0.) for days,m in centers[a,i]]
        out[key] = info,coefs
    return out


def adjust(q,h,model,control=False):
    v = pd.DataFrame(index=q.index,columns=[0,'v0',*K,*[f'd{k}' for k in K]],dtype=float)
    details = []
    for t,g in q.groupby('ticker'):
        w = g[edge.COMMON].to_numpy()
        s = g.edge.to_numpy()
        (p,width,projection,sigma,n,count),coefs = model[h,t]
        c = spell.baseline(g,h,*p)[1]
        d = c*np.exp(spell.predict(w[:,:2],w[:,2],width)[0])
        v.loc[g.index,0] = c
        v.loc[g.index,'v0'] = c
        ok = np.isfinite(w).all(1)&np.isfinite(s)&g.episode.notna().to_numpy()
        a = np.where(ok,scale.normalize(w,s,projection,sigma if n>=22 else 0.),0.)
        for j,(k,(days,m,gamma)) in enumerate(zip(K,coefs)):
            shift = gamma*a
            v.loc[g.index,k] = d*np.exp(shift)
            v.loc[g.index,f'd{k}'] = d
            if control:
                other = [cf[j][2] for (hh,tt),(_,cf) in model.items() if hh==h and tt!=t]
                assert len(other)==16
                v.loc[g.index,f'o{k}'] = a*(math.fsum(other)/16)
                v.loc[g.index,f'a{k}'] = shift
            details.append(dict(h=h,ticker=t,k=k,n=n,days=days,episodes=count,scale=sigma,
                prior=m,gamma=gamma,available=int(ok.sum()),changed=int((abs(shift)>1.e-12).sum())))
    return v,details


def transfer(branch):
    year = day.VAL[branch]
    data = prepare(f'{year}-12-31')
    cut = pd.Timestamp(year,1,1)
    model = fit(data,cut)
    z = data[1]
    for h,g in z[(z.date>=cut)&(z.tp.dt.year==year)&(z.y>0)].groupby('h'):
        v = adjust(g,h,model,True)[0]
        for k in K:
            d = v[f'd{k}']
            a,b = v[f'a{k}'],v[f'o{k}']
            own = day.decompose(g,v[k])
            other = day.decompose(g,d*np.exp(b))
            delta = [difference((g.y.loc[idx]/d.loc[idx]).to_numpy(),a.loc[idx].to_numpy(),
                                b.loc[idx].to_numpy()) for idx in g.groupby('ticker').groups.values()]
            yield dict(branch=branch,h=h,k=k,n=len(g),own=own['total'],other=other['total'],
                       personal=own['personal'],other_personal=other['personal'],
                       better=sum(x<0 for x in delta)),sum(x!=0 for x in delta)


if __name__=='__main__':
    check = '--check' in sys.argv
    scale.preflight()
    day.early(544,sys.modules[__name__],check)
    rows,changed = zip(*(pair for b in ('full','T2019') for pair in transfer(b)))
    print('nonzero by branch,h,k',changed)
    day.save(ROOT/'early_544/transfer.csv',pd.DataFrame(rows).to_csv(index=False),check)
    cols = ['branch','block','h','k','n','control','diagonal']
    early = [pd.read_csv(ROOT/f'early_{n}/validation.csv')[cols] for n in (543,544)]
    pd.testing.assert_frame_equal(*early,check_exact=True)

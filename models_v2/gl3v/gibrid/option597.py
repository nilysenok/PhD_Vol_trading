"""К600. Point-in-time option information against the filtered equity path."""
import numpy as np
import pandas as pd
from .revisions596 import H, N, trajectory, logmean, solve, matured, labels
from . import rvi470

RULES = ('B','XP','W','L','E','D','T','A','V','O','J','K','Q')
COLS = ((),(0,),(1,),(2,),(3,),(3,4),(3,4,5),(3,4,6),(0,2),(0,2,3,4),(0,2,3,4,5))


def read(end):
    if end not in ('2016-12-31','2018-12-31'):
        raise ValueError('development')
    grid,info = rvi470.read(end)
    refs = pd.read_csv(rvi470.ROOT/'rvi470/INVENTORY.csv').set_index('end')
    if info['sha256']!=refs.loc[end,'sha256'] or not grid.index.is_monotonic_increasing:
        raise ValueError('grid')
    return {d:row for d,row in zip(grid.index.to_numpy('datetime64[D]'),grid.to_numpy())}


def bridge(values):
    if values.shape!=(51,) or not np.all(np.isfinite(values)&(values>0)):
        raise ValueError('bad grid')
    l = 2*np.log(values/100.)
    t = l[-1]-l[0]
    return np.array([l[-1],t,np.linalg.norm(np.diff(l)-t/50.)])


def predictors(histories,axis,grid):
    clock = np.unique(np.concatenate([h[0] for h in histories]))
    paths = np.full((len(clock),N),np.nan)
    shock = np.full_like(paths,np.nan)
    for i,(d,rev,path,v) in enumerate(histories):
        m = np.stack([np.exp(logmean(path[:,1:],v,k)) for k in range(1,23)]).mean(axis=0)
        paths[clock.searchsorted(d),i] = m
        shock[clock.searchsorted(d),i] = abs(rev[:,2])
    option = {day:bridge(row) for day,row in grid.items() if day<axis[-1]}
    x = np.zeros((len(axis),N,16))
    masks = np.zeros((len(axis),N),dtype=int)
    xp = np.empty((len(axis),N,3))
    for i,(d,rev,path,v) in enumerate(histories):
        pos = d.searchsorted(axis)
        if pos.min()<2:
            raise ValueError('initial window')
        current = path[:,pos]
        xp[:,i,:] = np.stack([np.exp(logmean(current,v,h+1)) for h in H],axis=1)
        tilt = logmean(current,v,1)-logmean(current,v,23)
        for j,k in enumerate(pos):
            e,u = d[k-2:k]
            z,r = clock.searchsorted([e,u])
            good = np.isfinite(shock[z])&np.isfinite(shock[r])
            if not good[i]:
                continue
            good[i] = False
            masks[j,i] = np.sum(1<<np.flatnonzero(good))
            if good.sum()<12 or e not in option or u not in option:
                continue
            me,mu = paths[z,good].mean(),paths[r,good].mean()
            lu,t,vu = option[u]
            le,_,ve = option[e]
            zu,ze = lu-np.log(252.*mu),le-np.log(252.*me)
            gap = int((u-e).astype(int))
            age = int((axis[j]-u).astype(int))
            row = np.array([np.log(1.e4*mu),np.log(mu/me),np.median(shock[r,good]),tilt[j],
                            np.log(xp[j,i,2]/mu),gap,age,zu,ze,zu-ze,t,abs(t)])
            x[j,i,:2] = 1.,good.sum()/16.
            x[j,i,2:14] = row/(1.+abs(row))
            x[j,i,14:] = vu/(.1+vu),ve/(.1+ve)
    return x,masks,xp


def estimate(archive,names,cut):
    params,record = {},[]
    for i,t in enumerate(names):
        x,_,y,tp = [np.concatenate(a) for a in zip(*(block[i] for block in archive))]
        if np.any(tp>=cut) or np.any(np.isnat(tp)):
            raise ValueError('immature')
        for rule,extra in zip(RULES[2:],COLS):
            idx = np.array(list(range(9))+[9+j for j in extra])
            fit = x[:,idx]
            singular = np.linalg.svd(fit,compute_uv=False)
            rank = int(np.sum(singular>singular.max(initial=0.)*1.e-10))
            w,g = solve(fit,y) if len(y)>=22 else (np.zeros(len(idx)),np.nan)
            params[i,rule] = idx,w
            record.append(dict(ticker=t,rule=rule,n=len(y),last=str(tp.max()) if len(y) else '',
                rank=rank,norm=g,**{f'b{j}':v for j,v in enumerate(w)}))
    return params,record


def issue(x,xp,b,params):
    forecasts = {'B':b,'XP':xp}
    for key in RULES[2:]:
        pred = xp.copy()
        for i in range(N):
            idx,w = params[i,key]
            pred[:,i] *= np.exp(np.einsum('ij,j->i',x[:,i][:,idx],w))
        if not (np.isfinite(pred)&(pred>0.)).all():
            raise ValueError('output')
        forecasts[key] = pred
    return forecasts


def gains(axis,tp,y,pred,pairs=(('L','W'),('D','W'),('V','A'))):
    ok = y>0.
    weights = 1./(N*ok.sum(axis=0))
    _,indices = np.unique(tp[ok],return_inverse=True)
    for k,parent in pairs:
        m,n = pred[k],pred[parent]
        linear = np.where(ok,y*(1./n-1./m),0.)*weights
        bias = np.where(ok,np.log(n/m),0.)*weights
        full = linear+bias
        s = full.sum(axis=1)
        v = np.bincount(indices,weights=full[ok])
        up = ok&((m-n)>1.e-14+1.e-10*abs(n))
        wrong = up&(y<=n)
        yield dict(signal=k,gain=full.sum(),linear=linear.sum(),logpart=bias.sum(),
                   pos=full[full>0].sum(),neg=full[full<0].sum(),best_s=s.max(),
                   best_v=v.max(),up=up.sum(),false_up=wrong.sum(),cost=full[wrong].sum())

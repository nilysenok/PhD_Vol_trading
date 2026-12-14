"""K527. Conditional activity in the preceding RVI path."""
import math
import sys
import numpy as np
import pandas as pd
from . import krug522_524 as core, rvi470
from .krug522_524 import memory, K, KEY, HS, ROOT

Z = ['level','z5','z22','z63']
PART = {5:['boundary'],22:['intra'],63:['boundary','intra']}


def path(grid):
    p = grid.to_numpy()
    if p.shape[1]!=51 or not (np.isfinite(p)&(p>0)).all():
        raise ValueError('invalid RVI grid')
    if not grid.index.is_unique or not grid.index.is_monotonic_increasing:
        raise ValueError('RVI dates')
    moves = np.log(p[:,1:]/p[:,:-1])
    rows = []
    for t,price,z in zip(grid.index,p[:,-1],moves):
        q = z*z
        e = math.fsum(q)
        if e==0:
            continue
        direct = math.fsum(z)**2/(50*e)
        turn = math.fsum(np.maximum(0.,-2*z[1:]*z[:-1]))/math.fsum(q[1:]+q[:-1])
        clock = math.fsum(np.arange(1,51)*q)/(50*e)
        rows.append((t,price,direct,turn,clock))
    return pd.DataFrame(rows,columns=['date']+Z).set_index('date')


def indicators(grid):
    v = path(grid)
    prior = v.expanding(min_periods=22).median().shift()
    return v.gt(prior).astype(float).where(prior.notna())


def dataset(a,index):
    x,b,raw = core.dataset(a)
    d = x.groupby('ticker').date.shift()
    x[Z] = index.reindex(d).to_numpy()
    b = b.merge(x[KEY+Z],on=KEY,validate='many_to_one')
    return x,b,raw


def prepare(end):
    grid,meta = rvi470.read(end)
    ref = pd.read_csv(ROOT/'rvi470/INVENTORY.csv').set_index('end').loc[end]
    if ref.sha256!=meta['sha256'] or len(grid)!=ref.full:
        raise ValueError('RVI snapshot')
    return dataset(core.history(end),indicators(grid))


def codes(q,part,k):
    s = q['above_'+part].fillna(0).to_numpy(int)
    d = 2*s+q.level.fillna(0).to_numpy(int)
    if k==0:
        return d
    return 2*d+q[f'z{k}'].fillna(0).to_numpy(int)


def table(ix,s,r,n,m):
    j = ix*m+s
    total = np.bincount(j,weights=r,minlength=n*m).reshape(n,m)
    counts = np.bincount(j,minlength=n*m).reshape(n,m)
    prior = (total.sum(0)+11)/(counts.sum(0)+22)
    return (total+22*prior)/(counts+22)


def fit(data,cut):
    model = core.fit(data,cut)
    pars,names,_ = model
    _,b,_ = data
    tables = {}
    ok = b[Z].notna().all(axis=1)&b.tp.lt(cut)&~b.drop_train
    for h in HS:
        t = b.loc[ok&b.h.eq(h)]
        v = memory.adjust(t,h,pars)[22]
        ix = names.get_indexer(t.ticker)
        for k,parts in {0:PART[63],**PART}.items():
            for part in parts:
                tables[h,k,part] = table(ix,codes(t,part,k),(t[part]/v).to_numpy(),
                                          len(names),8 if k else 4)
    return model,tables


def adjust(q,h,model):
    core_model,values = model
    pars,names,old = core_model
    v = memory.adjust(q,h,pars)[22]
    ix = names.get_indexer(q.ticker)
    if (ix<0).any() or q.loc[q.B.notna(),['above_boundary','above_intra']].isna().any(axis=None):
        raise ValueError('name or state unavailable')
    orig = {c:old[h,5,c][ix,q['above_'+c].fillna(0).to_numpy(int)] for c in PART[63]}
    out = pd.DataFrame({'v0':v,0:v*sum(orig.values())})
    details = []
    ok = q[Z].notna().all(axis=1).to_numpy()
    for k in K:
        for j,key in ((0,f'd{k}'),(k,k)):
            z = sum(values[h,j,c][ix,codes(q,c,j)] if c in PART[k] else orig[c] for c in orig)
            out[key] = (v*z).where(ok,out[0])
        if 'y' in q:
            diff = np.log(out[k]/out[f'd{k}']).to_numpy()
            flags = q[f'z{k}'].to_numpy()
            for t,idx in q.groupby('ticker').indices.items():
                hit = idx[ok[idx]]
                details.append(dict(h=h,ticker=t,k=k,n=len(idx),available=len(hit),
                    up=int((diff[hit]>1.e-12).sum()),down=int((diff[hit]<-1.e-12).sum()),
                    high=int(flags[hit].sum())))
    z = out.loc[q.B.notna()]
    if not (z.gt(0)&np.isfinite(z)).all(axis=None):
        raise ValueError('invalid RVI forecast')
    return out,details


def validation(branch):
    return core.validation(branch,sys.modules[__name__])


if __name__=='__main__':
    core.preflight()
    core.early(524,validation)

"""K553. Forecast identity, daily rank, and rank conditional on relative scale."""
import sys
import numpy as np
import pandas as pd

from . import krug549_551 as mem
from .krug549_551 import FEATURES, K, ROOT, prepare, day

EXTRA = ('transfer.csv',)


def scores(tasks):
    """Use only the second training interval. Date means include the recipient."""
    records = []
    for t,(f,y,dates) in tasks.items():
        records.append(pd.Series(y/f[:,0],index=dates,name=t))
    scale = pd.concat(records,axis=1)
    q = scale.mean(axis=1)
    q = q.where((scale.count(axis=1)>=2)&q.gt(0.),1.)
    out = {}
    for t,(f,y,dates) in tasks.items():
        ranks = np.sort(f,axis=1,kind='stable')
        standardized = y/q.loc[dates].to_numpy()
        out[t] = np.stack([mem.relative_loss(a,b).mean(0)
                           for a,b in [(f,y),(ranks,y),(ranks,standardized)]])
    return out


def allocate(names,tasks):
    local = {t:np.zeros(3,dtype=int) for t in names}
    if not tasks:
        return local,np.zeros(3,dtype=int)
    loss = scores(tasks)
    common = mem.choose(np.mean(list(loss.values()),axis=0))
    for t,r in loss.items():
        n = len(tasks[t][1])
        if len(loss)>1:
            other = np.mean([w for s,w in loss.items() if s!=t],axis=0)
            r = (n*r+17*other)/(n+17)
        local[t] = mem.choose(r)
    return local,common


def fit(data,cut):
    stat,result = day.fit(data,cut),{}
    names = sorted(data[0].ticker.unique())
    if len(names)!=17:
        raise ValueError('panel')
    choices = {}
    for h,z in mem.mature(data,cut).groupby('h'):
        tasks = {}
        for t,g in z.groupby('ticker'):
            p,width,_ = mem.order.controls(g,h,stat[h].loc[t,22])
            na,ns,c,f,_,y = mem.stages(g,cut)
            if min(na,ns)>=22:
                valid = mem.profile(g)[0] & g.date.ge(cut-pd.Timedelta(days=126)).to_numpy()
                dates = g.tp.to_numpy()[valid]
                if len(dates)!=ns or not (dates<cut).all():
                    raise ValueError('training scale')
                tasks[t] = f,y,dates
            result[h,t] = p,width,(na,ns,c)
        choices[h] = allocate(names,tasks)
    return stat,result,choices,names


def predictions(g,h,t,model):
    stat,result,choices,names = model
    d,(na,ns,c) = mem.fallback(g,h,t,stat,result,(0,0,None))
    ok,x,_ = mem.profile(g)
    if min(na,ns)<22:
        ok[:] = False
        f = np.empty((0,3))
    else:
        f = x*c
    j,common = choices[h] if h in choices else allocate(names,{})
    return d,na,ns,ok,f,np.sort(f,axis=1,kind='stable'),j,common


def adjust(q,h,model):
    out,rows = mem.frame(q),[]
    for t,g in q.groupby('ticker'):
        d,na,ns,ok,f,r,local,common = predictions(g,h,t,model)
        out.loc[g.index] = np.repeat(d[:,None],len(out.columns),axis=1)
        ix = g.index[ok]
        out.loc[ix,'v0'] = f[:,0]
        reordered = int(np.any(r!=f,axis=1).sum())
        for i,k in enumerate(K):
            mat = f if i==0 else r
            own,shared = local[t][i],common[i]
            out.loc[ix,k] = mat[:,own]
            out.loc[ix,f'd{k}'] = mat[:,shared]
            rows.append(dict(h=h,ticker=t,k=k,n_a=na,n_s=ns,available=len(f),
                 j=own,common=shared,changed=int((abs(np.log(mat[:,own]/mat[:,shared]))>mem.TOL).sum()),
                 reordered=reordered))
    return out,rows


def shifts(q,h,model):
    names = model[-1]
    if set(q.ticker)!=set(names):
        raise ValueError('missing validation recipient')
    result = []
    for j,t in enumerate(names):
        g = q[q.ticker==t]
        d,_,_,ok,f,r,local,_ = predictions(g,h,t,model)
        indices = np.array([local[names[(j+s)%17]] for s in range(17)])
        y = g.y.to_numpy()
        block = []
        for i,mat in enumerate((f,r,r)):
            v = np.repeat(d[:,None],17,axis=1)
            v[ok] = mat[:,indices[:,i]]
            ratio = y[:,None]/v
            loss = (ratio-np.log(ratio)-1).mean(0)
            changed = (abs(np.log(v/v[:,[0]]))>mem.TOL).sum(0)
            block.append(np.stack((loss,indices[:,i]!=indices[0,i],changed)))
        result.append(block)
    total = np.sum(result,axis=0)
    total[:,0,:] /= 17
    return total


def transfer(branch):
    year = day.VAL[branch]
    data = prepare(f'{year}-12-31')
    cut = pd.Timestamp(year,1,1)
    model = fit(data,cut)
    z = data[1]
    for h,g in z[(z.date>=cut)&(z.tp.dt.year==year)&(z.y>0)].groupby('h'):
        totals = shifts(g,h,model)
        for k,values in zip(K,totals):
            for s,(m,n,b) in enumerate(values.T[1:],1):
                yield dict(branch=branch,h=h,k=k,shift=s,m17=m,changed_names=int(n),changed_rows=int(b))


if __name__=='__main__':
    check = '--check' in sys.argv
    mem.preflight()
    day.early(550,sys.modules[__name__],check)
    prev = pd.read_csv(ROOT/'early_549/validation.csv',float_precision='round_trip')
    got = pd.read_csv(ROOT/'early_550/validation.csv',float_precision='round_trip')
    np.testing.assert_array_equal(prev.control,got.control)
    rows = pd.DataFrame([r for b in ('full','T2019') for r in transfer(b)])
    assert len(rows)==288
    day.save(ROOT/'early_550/transfer.csv',rows.to_csv(index=False),check)

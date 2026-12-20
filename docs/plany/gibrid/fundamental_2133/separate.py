"""Sharp bounds for a free common scale and a fixed product of individual forecasts."""
import sys
import numpy as np
import pandas as pd
from . import inputs,extend,release
from .inputs import HERE,bank,settlement
from ..waves_1634 import screen


def q(r):
    return r-1-np.log(r)


def level_profile(y,f,w):
    r=np.where(y>0,y/f,1.)
    total=np.sum(w*q(r))
    mass=w.sum(1)
    a=np.divide((w*r).sum(1),mass,out=np.ones(len(w)),where=mass>0)
    common=np.dot(mass,q(a))
    profile=np.sum(w*q(r/a[:,None]))
    assert abs(total-common-profile)<1e-12
    return common,profile


def fixed_product(r,w):
    complete=w.min(1)>0
    if not complete.any():
        return 0.
    z=w[complete]
    log_product=np.log(r[complete]).sum(1)
    low=-z.min(1)
    high=z.max(1)*np.maximum(1.,np.exp(log_product/17))
    for _ in range(70):
        mid=(low+high)*.5
        left=np.log1p(mid[:,None]/z).sum(1)<log_product
        low=np.where(left,mid,low)
        high=np.where(left,high,mid)
    lam=high[:,None]
    target=1+lam/z
    assert target.min()>0
    ln=np.log(r[complete]/target)
    assert np.max(abs(ln.sum(1)))<1e-10
    # inf of the Lagrangian in the 17 unconstrained shifts.
    dual=np.sum(lam*(1+np.log(r[complete]))-(z+lam)*np.log1p(lam/z))
    primal=np.sum(z*q(target))
    assert abs(dual-primal)<1e-11
    return float(max(0.,min(dual,primal)))


def scales(y,f,w,r):
    valid=w>0
    n=valid.sum(0)
    weights=w*f
    order=np.argsort(r,axis=1)
    sorted_w=np.take_along_axis(weights,order,axis=1)
    j=np.argmax(2*sorted_w.cumsum(1)>=weights.sum(1,keepdims=True),axis=1)
    scale=r[np.arange(len(y)),order[np.arange(len(y)),j]]
    low=np.sum(weights*abs(r-scale[:,None]))
    # A subgradient of zero exists at each weighted median.
    for sign in (-1,1):
        assert np.all((weights*(sign*(r-scale[:,None])>0)).sum(1)<=weights.sum(1)/2+1e-14)
    lo=np.where(valid,r,np.inf).min(1)
    hi=np.where(valid,r,0.).max(1)
    lo[~valid.any(1)]=hi[~valid.any(1)]=1.
    s=scale.copy()
    best=low
    for _ in range(60):
        err=np.where(valid,s[:,None]*f-y,0.)
        rms=np.sqrt((err**2).sum(0)/n)
        u=np.divide(w,rms,where=rms>0,out=np.zeros_like(w))
        g=(u*f*err).sum(1)
        support=np.where(g>0,lo,hi)
        witness=rms.mean()+np.dot(g,support-s)
        # Recompute the dual via the norm inequality at the minimizing endpoint.
        dual=np.sum(u*err*np.where(valid,support[:,None]*f-y,0.))
        assert abs(dual-witness)<1e-12
        best=max(best,min(witness,dual))
        if rms.mean()-best<1e-12:
            break
        denom=(u*f*f).sum(1)
        s=np.divide((u*f*f*r).sum(1),denom,out=s.copy(),where=denom>0)
    return low,best


def limits(y,f):
    good=y>0
    w=good/(17*good.sum(0))
    r=np.where(good,y/f,1.)
    a,b=level_profile(y,f,w)
    prod=fixed_product(r,w)
    mae,rmse=scales(y,f,w,r)
    assert prod<=a+b+1e-11 and rmse>=mae
    return dict(total=a+b,common_min=b,product_min=prod,mae=mae,rmse=rmse,complete=int(good.all(1).sum()))


def episodes(hist,s,end):
    tally=np.zeros((22,3),int)
    counts=np.zeros(4,int)
    for d,r in hist:
        last=d.searchsorted(end,side='right')
        a=d.searchsorted(s[0])
        values=r[:last]
        w=np.lib.stride_tricks.sliding_window_view(values,23)
        n=(w[:,:22]>0).sum(1)
        avg=np.maximum(w[:,:22],0).sum(1)/np.maximum(1,n)
        on=np.full(last,-1)
        on[22:]=np.where((values[22:]>0)&(n>0),values[22:]/np.where(avg>0,avg,1)>2+1e-10,-1)
        starts=np.where((on[a:last]==1)&(on[a-1:last-1]==0))[0]+a
        counts[0]+=len(starts)
        counts[1]+=int(on[last-1]==1)
        counts[2]+=int(on[a]==1 and on[a-1]==1)
        counts[3]+=int((on[a:last]<0).sum())
        origin=d.searchsorted(s)
        keep=(origin<last)&(d[np.minimum(origin,last-1)]==s)
        assert np.array_equal(origin[keep],np.arange(a,last))
        for h in range(1,23):
            j=origin[keep & (origin+h<last)]
            ids=j[values[j+h]>0]
            series=on[ids[:,None]+np.arange(-1,h+1)]
            ongoing=(series==1).all(1)
            tally[h-1]+=[len(ids),int(ongoing.sum()),int((series[:,-1]==1).sum())]
    return counts,tally


def run(write):
    for name in ('SEPARATE.md','separate.py','result/RECEIPT.json'):
        bank.ref.frozen(HERE/name)
    receipt=bank.read(release.OUT/'RECEIPT.json')
    for name,key in receipt['outputs'].items():
        assert bank.ref.digest(release.OUT/name)==key
    db,data=inputs.build()
    prices=bank.score.controls(bank.source.OLD)[0]
    lock=bank.read(release.OUT/'LOCK.json')
    recorded=pd.read_csv(release.OUT/'trail.csv')
    rows,spells,detail=[],[],[]
    with np.load(release.OUT/'parameters.npz',allow_pickle=False) as reg:
        for key in data:
            tag,block=key.split('_')
            if '2014' in block:
                end=np.datetime64('2014-12-31')
                s=np.unique(np.concatenate([d for d,v in settlement.history(tag,False)]))
                s=s[(s>=np.datetime64('2014-10-01'))&(s<=end)]
            else:
                end=bank.schedule()[key+'_1']['end']
                s=db[key+'_1']['s']
            n,t=episodes(settlement.history(tag,False),s,end)
            np.testing.assert_array_equal(t[:,0],(data[key][0][2]>0).sum((0,1)))
            for h,(m,c,active) in enumerate(t,start=1):
                spells.append(dict(branch=tag,block=block,h=h,new=n[0],right=n[1],left=n[2],invalid=n[3],
                                   mature=m,continuous=c,active=active))
            if '2014' in block:
                continue
            B,X,_,_=data[key][0]
            x=extend.extend(B,X,1,0)
            pred={str(num):B[...,None]*np.exp(np.einsum('tij,hj->tih',x,reg[f'{key}_{num}']))
                  for num in (2134,2136,2142)}
            for h in range(1,23):
                k=key+'_'+str(h)
                y,v=release.truth(key,h,data,db)
                forecasts={name:arr[:,:,h-1] for name,arr in pred.items()}
                assert all(release.HASH(f)==lock[k]['forecasts'][name] for name,f in forecasts.items())
                valid=y>0
                w=valid/(17*valid.sum(0))
                if h in inputs.ANCHORS:
                    forecasts.update({name:db[k]['V'][bank.N.index(name)] for name in ('DYN842_D','DYN842_J')})
                    bounds=limits(y,forecasts['2142'])
                    bench=min(prices[k][name][0] for name in bank.N)
                    _,rm,ma=np.minimum(prices[k]['XP'],prices[k]['L_J'])
                    common=int(bounds['common_min']<=bench+1e-11 and bounds['mae']<=ma+1e-12 and bounds['rmse']<=rm+1e-12)
                    profile=int(bounds['product_min']<=bench+1e-11)
                    rows.append(dict(branch=tag,block=block,h=h,**bounds,benchmark=bench,
                                     rmse_gap=bounds['rmse']-rm,mae_gap=bounds['mae']-ma,
                                     common=common,profile=profile))
                if 'Q' not in block:
                    for name,f in forecasts.items():
                        common,profile=level_profile(y,f,w)
                        r=np.where(valid,y/f,1.)
                        prod=fixed_product(r,w)
                        truth=(prices[k][name][0] if name.startswith('DYN') else
                               recorded.loc[(recorded['round']==int(name))&(recorded.block==block)&(recorded.h==h),'loss'].item())
                        assert abs(common+profile-truth)<1e-11
                        detail.append(dict(year=block,h=h,name=name,total=truth,level=common,profile=profile,
                                           fixed_product=prod))
    for name,items in [('structural_bounds',rows),('spells',spells),('components',detail)]:
        screen.save(HERE/(name+'.csv'),pd.DataFrame(items),write)
    df=pd.DataFrame(rows)
    for flag in (True,False):
        subset=df[df.block.str.contains('Q')==flag]
        print(subset.groupby(['branch','h'])[['common','profile']].sum())


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))

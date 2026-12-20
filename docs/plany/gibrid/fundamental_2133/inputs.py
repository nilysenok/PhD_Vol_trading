"""Reconcile 22 future observations to the three old calendars. No current-day input."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from ..waves_1634 import bank,settlement
from ..waves_884 import bars
from . import verify_path,verify_features

HERE=Path(__file__).resolve().parent
ANCHORS=(1,5,22)


def extra(frame,days,name):
    stamps=frame.timestamp.to_numpy(dtype='datetime64[m]')
    prices=frame.close.to_numpy()
    assert np.all(stamps[1:]>stamps[:-1]) and (prices>0).all() and np.isfinite(prices).all()
    gap=(stamps[1:]-stamps[:-1]).astype(int)
    day=stamps[1:].astype('datetime64[D]')
    minute=(stamps[1:]-day).astype('timedelta64[m]').astype(int)
    ok=(gap==10)&(minute>=610)&(minute<=1100)&(day>=days[0])
    slots=((minute[ok]-610)//10)
    assert (minute[ok]%10==0).all()
    idx=days.searchsorted(day[ok])
    np.testing.assert_array_equal(days[idx],day[ok])
    seen=np.zeros((len(days),50),bool)
    e=np.zeros_like(seen,dtype=float)
    seen[idx,slots]=True
    e[idx,slots]=np.log(prices[1:][ok]/prices[:-1][ok])**2
    before=np.cumsum(e,axis=1)[:,:-1]
    total=(before*e[:,1:]).sum(1)
    near=sum((e[:,:-j]*e[:,j:]).sum(1) for j in (1,2,3))
    valid=(total>0)&(seen.sum(1)>=10)
    if name=='IRAO':
        valid&=days!=np.datetime64('2015-01-20')
    return np.divide(near,total,where=valid,out=np.zeros(len(days)))


def histories(tag):
    a=settlement.history(tag,False)
    b=settlement.history(tag,True)
    end=bars.ENDS[tag]
    assert end in ('2016-12-31','2018-12-31')
    catalog=pd.read_csv(bars.SOURCES).set_index(['end','ticker'],verify_integrity=True)
    primary,other=[],[]
    for name,(d,r),(dates,rv) in zip(bars.NAMES,a,b):
        raw=bars.parts522.read(name,end)
        row=catalog.loc[(end,name)]
        assert len(raw)==row.rows and bars.parts522.digest(raw)==row.sha256
        assert d[-1]<=np.datetime64(end) and raw.timestamp.max().normalize()<=pd.Timestamp(end)
        np.testing.assert_array_equal(d,dates)
        np.testing.assert_allclose(r,rv,rtol=1e-10,atol=1e-14)
        u=extra(raw,d,name)
        v=verify_features.extra(raw,dates,name)
        np.testing.assert_allclose(u,v,rtol=1e-10,atol=1e-13)
        assert np.isfinite(u).all() and u.min()>=0 and u.max()<=1+1e-12
        mid=len(d)//2
        keep=raw.timestamp<pd.Timestamp(d[mid])
        poisoned=raw.copy()
        poisoned.loc[~keep,'close']=123.456
        for f in (extra,verify_features.extra):
            for frame,axis in [(raw[keep],d[:mid]),(poisoned,d)]:
                np.testing.assert_allclose(f(frame,axis,name)[:mid],u[:mid],rtol=1e-10,atol=1e-13)
        primary.append((d,r,u))
        other.append((dates,rv,v))
    return primary,other


def make(hist,s):
    idx=np.stack([d.searchsorted(s)-1 for d,_,_ in hist],axis=1)
    assert idx.min()>=65
    raw=np.stack([r[idx[:,i,None]-np.arange(66)] for i,(_,r,_) in enumerate(hist)],axis=1)
    U=np.stack([v[idx[:,i]] for i,(_,_,v) in enumerate(hist)],axis=1)
    def mean(x,default):
        n=(x>0).sum(axis=-1)
        return np.where(n>0,np.where(x>0,x,0.).sum(axis=-1)/np.maximum(n,1),default)
    B=mean(raw,.0004)
    factors=[np.log(mean(raw[...,:k],B)/B) for k in (1,5,22)]
    level=np.stack([mean(raw[...,k+1:k+23],np.inf) for k in range(3)],axis=2)
    ratios=raw[:,:,:3]/level
    age=np.cumprod(ratios>2+1e-10,axis=2).sum(axis=2)
    impulse=np.log(np.maximum(1.,ratios[...,0]/2))
    hits=[impulse*(age==k) for k in (1,2,3)]
    def others(x):
        return (x.sum(1,keepdims=True)-x)/16
    front=np.stack([np.ones_like(B),*factors,*map(others,factors),*hits,others(hits[0])],axis=2)
    eye=np.broadcast_to(np.eye(17),(len(s),17,17))
    X=np.concatenate([front,eye,eye*factors[0][...,None],U[...,None],others(U)[...,None]],axis=2)
    return B,X


def targets(hist,s,end):
    y=np.zeros((len(s),17,22))
    v=np.full(y.shape,np.datetime64('NaT','D'))
    for i,(d,r,_) in enumerate(hist):
        j=d.searchsorted(s)
        found=(j<len(d))&(d[np.minimum(j,len(d)-1)]==s)
        nxt=j[:,None]+np.arange(1,23)
        t,h=np.nonzero(found[:,None]&(nxt<d.searchsorted(end,side='right')))
        values=r[nxt[t,h]]
        y[t,i,h]=np.where(values>0,values,0.)
        v[t,i,h]=d[nxt[t,h]]
    return y,v


def get(tag,hist,other,s,end):
    b,x=make(hist,s)
    c,z=verify_features.make(other,s)
    y,v=targets(hist,s,end)
    r,t=verify_path.targets([(d,val) for d,val,u in other],s,end)
    for a,d in [(b,c),(x,z),(y,r)]:
        np.testing.assert_allclose(a,d,rtol=1e-10,atol=1e-13)
        assert np.isfinite(a).all()
    np.testing.assert_array_equal(y>0,r>0)
    np.testing.assert_array_equal(v,t)
    assert ((v>s[:,None,None])&(v<=end)|np.isnat(v)).all()
    mid=len(s)//2
    for func,src in [(make,hist),(verify_features.make,other)]:
        prefix=[(d[d<s[mid]],a[d<s[mid]],u[d<s[mid]]) for d,a,u in src]
        bad=[(d,np.where(d>=s[mid],1.2,a),np.where(d>=s[mid],.25,u)) for d,a,u in src]
        for trial in (prefix,bad):
            bb,xx=func(trial,s[:mid+1])
            np.testing.assert_allclose(bb,b[:mid+1],rtol=1e-11,atol=1e-13)
            np.testing.assert_allclose(xx,x[:mid+1],rtol=1e-11,atol=1e-13)
        yy,dd=targets(prefix,s,s[mid]-np.timedelta64(1,'D'))
        np.testing.assert_allclose(yy,np.where(v<s[mid],y,0),rtol=1e-10,atol=1e-14)
        np.testing.assert_array_equal(dd,np.where(v<s[mid],v,np.datetime64('NaT')))
    return ((b,x,y,v),(c,z,r,t))


def build():
    db=bank.restore(Path(os.environ['GIBRID_CACHE']))
    schedule=bank.schedule()
    data={}
    for tag in ('full','T2019'):
        hist,other=histories(tag)
        days=np.unique(np.concatenate([d for d,_,_ in hist]))
        warm=days[(days>=np.datetime64('2014-10-01'))&(days<np.datetime64('2015-01-01'))]
        key=tag+'_2014Q4'
        data[key]=get(tag,hist,other,warm,np.datetime64('2014-12-31'))
        for code,meta in schedule.items():
            if meta['tag']!=tag or meta['h']!=1:
                continue
            key=code.rsplit('_',1)[0]
            s=db[code]['s']
            data[key]=get(tag,hist,other,s,meta['end'])
            for h in ANCHORS:
                old=db[f'{key}_{h}']
                np.testing.assert_array_equal(old['s'],s)
                for b,x,y,v in data[key]:
                    np.testing.assert_array_equal(v[:,:,h-1],old['v'])
                    np.testing.assert_array_equal(y[:,:,h-1]>0,old['y']>0)
                    np.testing.assert_allclose(y[:,:,h-1],np.where(old['y']>0,old['y'],0),rtol=1e-10,atol=1e-14)
        print('Source and clock',tag,len(data),flush=True)
    assert len(data)==20
    for k in data:
        if k.startswith('full_2015') or k=='full_2014Q4':
            for a,b in zip(data[k][0],data[k.replace('full','T2019')][0]):
                np.testing.assert_array_equal(a,b)
    return db,data


def training(data,key,side):
    tag,period=key.split('_')
    prior=sorted(k for k in data if k.startswith(tag+'_') and 'Q' in k and k<key)
    assert prior and len(prior)==(int(period[:4])-2015)*4+(int(period[-1]) if 'Q' in period else 1)
    cut=bank.schedule()[key+'_1']['cut']
    result=tuple(np.concatenate(items) for items in zip(*(data[k][side] for k in prior)))
    b,x,y,v=result
    assert (v[y>0]<cut).all() and b.shape==x.shape[:2]==y.shape[:2]
    return result


if __name__=='__main__':
    build()

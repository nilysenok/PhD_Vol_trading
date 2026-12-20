"""Chronological scale calibration of locked physical interventions."""
import json
import numpy as np
from ..waves_884 import feedback
from ..waves_884.experiment import NAMES, compare, io, require
from . import third, issue
from .next import ROOT


def combine(K,origin,seen):
    ok=origin[None]>=0
    q=np.take_along_axis(K,np.maximum(origin,0)[None],axis=2)
    r=np.where(ok,seen[None]/q,0.)
    count=ok.sum(3,keepdims=True)
    total=r.sum(3,keepdims=True)
    daily=total/np.maximum(count,1)
    nh=ok.sum(1,keepdims=True)
    pooled=r.sum(1,keepdims=True)/np.maximum(nh,1)
    size=(nh>0).sum(3,keepdims=True)
    pool=pooled.sum(3,keepdims=True)/np.maximum(size,1)
    outside=count-ok
    rest=(total-r)/np.maximum(outside,1)
    relative=r/np.where(daily>0,daily,1.)
    def apply(x,d,normalize=False):
        factor=(5+np.cumsum(x*d,axis=2))/(5+np.cumsum(d,axis=2))
        if normalize:
            factor*=np.mean(1/factor,axis=3,keepdims=True)
        return K*np.clip(factor,.5,2.)
    return np.concatenate([apply(daily,count>0),apply(pool,size>0),apply(r,ok),
                           apply(rest,outside>0),apply(relative,ok&(count>=2),True)])


def certify(rv,keys,dates):
    days=dates.astype(int)
    source={}
    for i,name in enumerate(NAMES):
        index=np.flatnonzero(keys[:,i])
        index=index[index+issue.START_DAY<days[-1]]
        source[name]=(index+issue.START_DAY,np.column_stack([rv[index,i],np.zeros(len(index))]))
    verified=[feedback.certified(source,days,h) for h in issue.H]
    origin,seen=[np.stack([item[k] for item in verified]) for k in ('origin','seen')]
    require((origin<np.arange(len(days))[None,:,None]).all(),'EARLY')
    np.testing.assert_array_equal(origin>=0,seen>0)
    latest=seen.max(0)
    require(np.all((seen==0)|(seen==latest)),'SHARED')
    for h,idx,val in zip(issue.H,origin,seen):
        for i,name in enumerate(NAMES):
            d,z=source[name]
            loc=np.flatnonzero(idx[:,i]>=0)
            s=days[idx[loc,i]]
            p=d.searchsorted(s)
            np.testing.assert_array_equal(d[p],s)
            end=d[p+h]
            require(np.all(end<days[loc]) and np.all(end>=days[loc-1]),'MATURITY')
            np.testing.assert_array_equal(val[loc,i],z[p+h,0])
    return origin,seen


def release():
    from . import check_fourth
    packets,old,details,entries=third.release()
    for name,value in [('TRAIN',details),('LOCK',old)]:
        require(value==json.loads((ROOT/'results3'/f'{name}.json').read_text()),'PARENT_'+name)
    locks={}
    training={}
    for title in dict.fromkeys(k.rsplit('_',1)[0] for k in packets):
        keys=[title+'_'+str(h) for h in issue.H]
        args=entries[keys[0]][:3]
        require(all(np.array_equal(args[2],entries[k][2]) for k in keys),'GRID')
        idx,seen=certify(*args)
        k0,k1=[np.stack([packets[k][col][40:] for k in keys],axis=1) for col in (3,4)]
        a=combine(k0,idx,seen)
        b=check_fourth.combine(k1,idx,seen)
        T=len(args[2])
        require(a.shape==(50,3,T,17),'50')
        mid=T//2
        for func,inp,out in [(combine,k0,a),(check_fourth.combine,k1,b)]:
            compare(func(inp[:,:,:mid],idx[:,:mid],seen[:,:mid]),out[:,:,:mid],'EARLIER')
            alt=inp.copy()
            alt[:,:,mid:]*=2.7
            gone=idx.copy()
            gone[:,mid:]=-1
            fake=seen.copy()
            fake[:,mid:]=0
            compare(func(alt,gone,fake)[:,:,:mid],out[:,:,:mid],'POISON')
            compare(out[:,:,0],np.tile(inp[:,:,0],(5,1,1)),'COLD')
        for h,key in enumerate(keys):
            x,y,v,parent,ref=packets[key]
            pred,second=a[:,h].copy(),b[:,h].copy()
            da,dr=compare(pred,second,key)
            ratio=pred/np.tile(parent[40:],(5,1,1))
            require(ratio.min()>=.5-1e-12 and ratio.max()<=2+1e-12,'LIMITS')
            digest=[io.values_hash(f) for f in parent[40:]]
            require(digest==[old[key]['forecasts'][str(i)] for i in range(1274,1284)],'INPUT')
            for arr in (pred,second):
                arr.setflags(write=False)
            packets[key]=(x,y,v,pred,second)
            active=idx[h]>=0
            training[key]=dict(parents=digest,available=int(active.sum()),mornings=int(active.any(1).sum()),
                            first=int(np.argmax(active.any(1))) if active.any() else -1,
                            adjusted=(abs(np.log(ratio))>1e-12).sum(axis=(1,2)).tolist(),
                            bounds=((ratio<.5+1e-12)|(ratio>2-1e-12)).sum(axis=(1,2)).tolist())
            locks[key]=dict(labels=io.values_hash(y),forecasts={str(1284+i):io.values_hash(z) for i,z in enumerate(pred)},
                            history=old[key]['history'],abs=da,rel=dr)
        print('UPDATE',title,flush=True)
    return packets,locks,training,entries

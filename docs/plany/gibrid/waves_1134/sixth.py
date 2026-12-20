"""A lagged sign and synchrony experiment using signed QLIKE coefficients."""
from collections import defaultdict
import json
import numpy as np
from ..waves_884.experiment import compare, io, require, schedule
from . import issue, third, sync
from .next import ROOT
from .fifth import signed


def features(C):
    valid=np.isfinite(C)
    v=np.where(valid,C,0.)
    z=valid*(v.sum(-1,keepdims=True)/np.maximum(valid.sum(-1,keepdims=True),1))
    return np.repeat(z,10,axis=0),np.repeat(v-z,10,axis=0)


def combine(K,C,hist):
    c=np.zeros((50,3,2))
    if hist:
        z,u=features(np.concatenate([m for _,m,_ in hist],axis=1))
        ratios=np.concatenate([y/b for b,_,y in hist],axis=2)
        for h in range(3):
            use=ratios[0,h]>0
            r=np.tile(ratios[:,h][:,use],(5,1))
            c[:,h]=np.array([signed(*r0) for r0 in zip(z[:,use],u[:,use],r)])
    z,u=features(C)
    move=c[:,:,0,None,None]*z[:,None]+c[:,:,1,None,None]*u[:,None]
    return np.tile(K,(5,1,1,1))*np.exp(move),c


def past(series,days):
    axis,C,F=series
    rows=np.searchsorted(axis,days)-1
    require(rows.min()>=0 and np.all(axis[rows]<days),'MATURE')
    dates=np.array([max(axis[axis<day]) for day in days])
    np.testing.assert_array_equal(axis[rows],dates)
    return C[:,rows],F[:,rows],dates


def release():
    from . import check_sixth
    bank,support=sync.material()
    require(support==json.loads((ROOT/'SUPPORT.json').read_text()),'SUPPORT')
    packets,old,details,entries=third.release()
    for name,value in [('TRAIN',details),('LOCK',old)]:
        require(value==json.loads((ROOT/'results3'/f'{name}.json').read_text()),'PARENT_'+name)
    states,backup=defaultdict(list),defaultdict(list)
    locks={}
    training={}
    for title in dict.fromkeys(k.rsplit('_',1)[0] for k in packets):
        keys=[title+'_'+str(h) for h in issue.H]
        args=entries[keys[0]][:3]
        require(all(np.array_equal(args[2],entries[k][2]) for k in keys),'GRID')
        meta=schedule()[keys[0]]
        C,F,dates=past(bank[meta['tag']],args[2].astype(int))
        k0,k1=[np.stack([packets[k][col][40:] for k in keys],axis=1) for col in (3,4)]
        hist,second=states[meta['tag']],backup[meta['tag']]
        require(len(hist)==len(second)==old[keys[0]]['history'],'COLD')
        a,c=combine(k0,C,hist)
        b,w=check_sixth.combine(k1,F,second)
        err=issue.compare_all(c,w,1e-9)
        T=len(args[2])
        require(a.shape==(50,3,T,17) and c.shape==(50,3,2) and abs(c).max()<=1,'SHAPES')
        mid=T//2
        for func,inp,out,prev,data in [(combine,k0,a,hist,C),(check_sixth.combine,k1,b,second,F)]:
            part,c0=func(inp[:,:,:mid],data[:,:mid],prev)
            compare(part,out[:,:,:mid],'EARLIER')
            alt=inp.copy()
            alt[:,:,mid:]*=2.7
            gone=data.copy()
            gone[:,mid:]=np.nan
            poison,c1=func(alt,gone,prev)
            compare(poison[:,:,:mid],out[:,:,:mid],'POISON')
            issue.compare_all(c0,c1,1e-9)
            if not prev:
                compare(out,np.tile(inp,(5,1,1,1)),'COLD')
        if 'Q' in meta['block']:
            target=np.stack([packets[k][1] for k in keys])
            hist.append((k0,C,target))
            second.append((k1,F,target))
        for h,key in enumerate(keys):
            x,y,v,parent,ref=packets[key]
            pred,alt=a[:,h].copy(),b[:,h].copy()
            da,dr=compare(pred,alt,key)
            digest=[io.values_hash(f) for f in parent[40:]]
            require(digest==[old[key]['forecasts'][str(i)] for i in range(1274,1284)],'INPUT')
            for arr in (pred,alt):
                arr.setflags(write=False)
            packets[key]=(x,y,v,pred,alt)
            training[key]=dict(parents=digest,coef=c[:,h].tolist(),eligible=np.isfinite(C).sum((1,2)).tolist(),
                               error=err,cells=T*17,first=int(dates[0]),last=int(dates[-1]))
            locks[key]=dict(labels=io.values_hash(y),forecasts={str(1384+i):io.values_hash(z) for i,z in enumerate(pred)},
                            history=old[key]['history'],abs=da,rel=dr)
        print('MARKET',title,flush=True)
    return packets,locks,training,entries

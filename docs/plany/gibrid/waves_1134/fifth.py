"""News in forecasts of a common future session. Only lagged keys are available."""
from collections import defaultdict
import json
import numpy as np
from ..waves_884.experiment import compare, io, require, schedule
from . import issue, third
from .next import ROOT, minimize


def positions(live,lag):
    # The t-th row describes the previous issuance date. Never index today's key.
    j=np.full(live.shape,-1,dtype=int)
    for i,mask in enumerate(live.T):
        events=np.flatnonzero(mask)-1
        slots=np.cumsum(mask)-lag
        ok=slots>=0
        j[ok,i]=events[slots[ok]]
    return j


def features(K,live):
    signals=[]
    for lag,x,y in [(4,0,1),(17,1,2),(21,0,2),(4,0,0),(4,0,1)]:
        prev=positions(live,lag)
        have=prev>=0
        col=np.maximum(0,prev)
        b=np.take_along_axis(K[:,y],col[None],axis=1) if len(signals)!=4 else K[:,y]
        raw=np.where(have,np.log(K[:,x]/b),0.)
        signals.append(raw)
        if len(signals)==1:
            slope=np.log(K[:,0]/K[:,1])
            past=np.where(have,np.take_along_axis(slope,col[None],axis=1),0.)
        if len(signals)==4:
            np.testing.assert_allclose(signals[0],raw+past,atol=1e-12,rtol=0.)
    r=np.stack(signals)
    count=np.stack([(positions(live,lag)>=0) for lag in (4,17,21,4,4)])[:,None]
    common=count*(r.sum(-1,keepdims=True)/np.maximum(count.sum(-1,keepdims=True),1))
    return common.reshape(-1,*live.shape),(r-common).reshape(-1,*live.shape)


def signed(z,u,r):
    a,b=minimize(z,u,r)
    if a==0:
        a,b=minimize(-z,u,r)
        a=-a
    w=r*np.exp(-a*z-b*u)
    c=np.array([a,b])
    grad=c+np.array([np.sum((1-w)*z),np.sum((1-w)*u)])/17
    require(abs(c-np.clip(c-grad,-1.,1.)).max()<2e-11,'KKT5')
    return c


def combine(K,live,hist):
    c=np.zeros((50,3,2))
    if hist:
        prev=[features(b,m) for b,m,_ in hist]
        z,u=[np.concatenate(col,axis=1) for col in zip(*prev)]
        ratios=np.concatenate([y/b for b,_,y in hist],axis=2)
        for h in range(3):
            use=ratios[0,h]>0
            r=np.tile(ratios[:,h][:,use],(5,1))
            c[:,h]=np.array([signed(*r0) for r0 in zip(z[:,use],u[:,use],r)])
    z,u=features(K,live)
    move=c[:,:,0,None,None]*z[:,None]+c[:,:,1,None,None]*u[:,None]
    return np.tile(K,(5,1,1,1))*np.exp(move),c


def support(keys,days):
    stop=days[-1]-issue.START_DAY
    key=keys[:stop]
    idx=days[:-1]-issue.START_DAY
    actual=np.flatnonzero(key.any(axis=1))
    require(np.isin(actual[actual>=idx[0]],idx).all(),'MISSING_SESSION')
    live=np.vstack([np.zeros((1,17),dtype=bool),key[idx]])
    info=[]
    for lag in (4,17,21):
        pos=positions(live,lag)
        for i in range(17):
            valid=np.flatnonzero(pos[:,i]>=0)
            history=np.flatnonzero(key[:,i])
            place=np.searchsorted(history,days[valid]-issue.START_DAY)
            np.testing.assert_array_equal(history[place-lag],days[pos[valid,i]]-issue.START_DAY)
        info.append(int((pos>=0).sum()))
    return live,info


def alignment(entries):
    # Only after locking. Intersect valid labels on two already issued forecasts.
    checked=0
    for title in dict.fromkeys(k.rsplit('_',1)[0] for k in entries):
        for h,g in [(1,5),(5,22),(1,22)]:
            _,keys,s,y,v,_=entries[title+'_'+str(h)]
            _,_,_,yy,vv,_=entries[title+'_'+str(g)]
            live,_=support(keys,s.astype(int))
            pos=positions(live,g-h)
            for i in range(17):
                cur=np.flatnonzero((pos[:,i]>=0)&(y[:,i]>0))
                prior=pos[cur,i]
                ok=yy[prior,i]>0
                np.testing.assert_array_equal(y[cur[ok],i],yy[prior[ok],i])
                np.testing.assert_array_equal(v[cur[ok],i],vv[prior[ok],i])
                checked+=ok.sum()
    require(checked>0,'EMPTY')
    print('MATCHED TARGETS',int(checked),flush=True)


def release():
    from . import check_fifth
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
        live,num=support(args[1],args[2].astype(int))
        k0,k1=[np.stack([packets[k][col][40:] for k in keys],axis=1) for col in (3,4)]
        meta=schedule()[keys[0]]
        hist,second=states[meta['tag']],backup[meta['tag']]
        require(len(hist)==len(second)==old[keys[0]]['history'],'COLD')
        a,c=combine(k0,live,hist)
        b,w=check_fifth.combine(k1,live,second)
        err=issue.compare_all(c,w,1e-9)
        T=len(args[2])
        require(a.shape==(50,3,T,17) and c.shape==(50,3,2) and abs(c).max()<=1,'SHAPES')
        mid=T//2
        for func,inp,out,prev in [(combine,k0,a,hist),(check_fifth.combine,k1,b,second)]:
            part,c0=func(inp[:,:,:mid],live[:mid],prev)
            compare(part,out[:,:,:mid],'EARLIER')
            alt=inp.copy()
            alt[:,:,mid:]*=2.7
            gone=live.copy()
            gone[mid:]=~gone[mid:]
            poison,c1=func(alt,gone,prev)
            compare(poison[:,:,:mid],out[:,:,:mid],'POISON')
            issue.compare_all(c0,c1,1e-9)
            compare(out[:,:,:4],np.tile(inp[:,:,:4],(5,1,1,1)),'COLD')
        if 'Q' in meta['block']:
            target=np.stack([packets[k][1] for k in keys])
            hist.append((k0,live,target))
            second.append((k1,live,target))
        for h,key in enumerate(keys):
            x,y,v,parent,ref=packets[key]
            pred,alt=a[:,h].copy(),b[:,h].copy()
            da,dr=compare(pred,alt,key)
            digest=[io.values_hash(f) for f in parent[40:]]
            require(digest==[old[key]['forecasts'][str(i)] for i in range(1274,1284)],'INPUT')
            for arr in (pred,alt):
                arr.setflags(write=False)
            packets[key]=(x,y,v,pred,alt)
            training[key]=dict(parents=digest,coef=c[:,h].tolist(),eligible=num,error=err,cells=live.size)
            locks[key]=dict(labels=io.values_hash(y),forecasts={str(1334+i):io.values_hash(z) for i,z in enumerate(pred)},
                            history=old[key]['history'],abs=da,rel=dr)
        print('REVISION',title,flush=True)
    return packets,locks,training,entries

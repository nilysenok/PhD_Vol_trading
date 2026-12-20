"""Re-estimate an interpolating weight, separately for upward and downward forecasts."""
from collections import defaultdict
import json
import numpy as np
from ..waves_884.experiment import compare, io, require, schedule, score
from . import issue,third,fifth,sixth,sync
from .next import ROOT
from .hull import SELECT


def fit(z,r):
    def terms(b):
        v=r*np.exp(-b*z)
        return b+np.sum((1-v)*z)/17,1+np.sum(z*z*v)/17
    if terms(0.)[0]>=0.:
        return 0.
    if terms(1.)[0]<=0.:
        return 1.
    left=0.
    right=1.
    b=.5
    for _ in range(70):
        g,h=terms(b)
        if abs(g)<1e-12:
            return b
        if g>0:
            right=b
        else:
            left=b
        guess=b-g/h
        b=guess if left<guess<right else .5*(left+right)
    raise RuntimeError('SCALAR_KKT')


def combine(K,V,hist):
    c=np.zeros((50,2))
    if hist:
        y=np.concatenate([t[2] for t in hist])
        prior=np.concatenate([t[0] for t in hist])
        valid=y>0
        r=y[valid]/prior[valid]
        old=np.concatenate([t[1] for t in hist],axis=1)
        for i,col in enumerate(old):
            w=np.log(col[valid]/prior[valid])
            c[i,0]=fit(w,r)
            for k,mask in enumerate([w>0,w<0]):
                c[i+25,k]=fit(w[mask],r[mask])
    z=np.log(V/K)
    a=c[:25,0,None,None]*z
    b=c[25:,0,None,None]*np.maximum(0,z)+c[25:,1,None,None]*np.minimum(0,z)
    return K*np.exp(np.concatenate([a,b])),c


def read(w,name):
    return json.loads((ROOT/f'results{w}/{name}.json').read_text())


def envelopes(packets,entries):
    bank,coverage=sync.material()
    require(coverage==json.loads((ROOT/'SUPPORT.json').read_text()),'SUPPORT')
    state=[(n,read(n,'TRAIN'),read(n,'LOCK')) for n in (5,6)]
    result={}
    for key in packets:
        if not key.endswith('_22'):
            continue
        tag,date,_=key.split('_')
        trio=[f'{tag}_{date}_{h}' for h in issue.H]
        K=np.stack([packets[name][3][40:] for name in trio],axis=1)
        _,keys,s,_,_,_=entries[key]
        live,_=fifth.support(keys,s.astype(int))
        C,_,_=sixth.past(bank[tag],s.astype(int))
        group=[K[7,2]]
        for w,train,old in state:
            c=np.asarray(train[key]['coef'])
            z,u=fifth.features(K,live) if w==5 else sixth.features(C)
            change=c[:,0,None,None]*z+c[:,1,None,None]*u
            for i,arr in enumerate(np.tile(K[:,2],(5,1,1))*np.exp(change)):
                num=1134+(w-1)*50+i
                if num in SELECT:
                    require(io.values_hash(arr)==old[key]['forecasts'][str(num)],'ENVELOPE')
                    group.append(arr)
        require(len(group)==9,'FAMILY')
        result[key]=np.min(group,axis=0),np.max(group,axis=0)
    return result


def release():
    from . import check_seventh
    packets,old,details,entries=third.release()
    require(details==read(3,'TRAIN') and old==read(3,'LOCK'),'PARENT')
    limits=envelopes(packets,entries)
    history=defaultdict(list)
    backup=defaultdict(list)
    locks={}
    training={}
    for key,(x,y,v,prog,alt) in packets.items():
        meta=schedule()[key]
        axis=meta['tag'],meta['h']
        hist,second=history[axis],backup[axis]
        require(len(hist)==len(second)==old[key]['history'],'PRIOR')
        bank=dict(x)
        with np.load(issue.OLD/'native'/(key+'.npz'),allow_pickle=False) as data:
            bank.update(dict(zip(data['rules'],data['forecasts'])))
        V=np.stack([bank[name] for name in score.CONTROLS])
        require(len(V)==25,'CONTROLS')
        K,B=prog[47],alt[47]
        require(io.values_hash(K)==old[key]['forecasts']['1281'],'1281')
        a,c=combine(K,V,hist)
        b,k=check_seventh.combine(B,V,second)
        require(a.shape==(50,len(y),17) and c.shape==(50,2) and
                np.all((c>=0)&(c<=1)) and not c[:25,1].any(),'FORM')
        da,dr=compare(a,b,key)
        diff=issue.compare_all(c,k,1e-9)
        for chunk in (a[:25],a[25:]):
            require((chunk>=np.minimum(K,V)*(1-1e-12)).all() and
                    (chunk<=np.maximum(K,V)*(1+1e-12)).all(),'RANGE')
        for func,inp,prior,out,coef in [(combine,K,hist,a,c),(check_seventh.combine,B,second,b,k)]:
            m=len(y)//2
            partial,w=func(inp[:m],V[:,:m],prior)
            compare(partial,out[:,:m],'PREFIX')
            issue.compare_all(w,coef,1e-9)
            p=inp.copy()
            p[m:]*=2.1
            q=V.copy()
            q[:,m:]*=.41
            compare(func(p,q,prior)[0][:,:m],out[:,:m],'POISON')
        a.setflags(write=False)
        b.setflags(write=False)
        packets[key]=(x,y,v,a,b)
        outside=[]
        if key in limits:
            lo,hi=limits[key]
            outside=((a<lo*(1-1e-12))|(a>hi*(1+1e-12))).sum((1,2)).tolist()
        training[key]=dict(parent=old[key]['forecasts']['1281'],controls=list(score.CONTROLS),
                           coef=c.tolist(),error=diff,beyond=outside,issued=K.size)
        locks[key]=dict(labels=io.values_hash(y),forecasts={str(1434+i):io.values_hash(z) for i,z in enumerate(a)},
                        history=len(hist),abs=da,rel=dr)
        if 'Q' in meta['block']:
            hist.append((K,V,y))
            second.append((B,V,y))
        print('EXTEND',key,flush=True)
    return packets,locks,training,entries

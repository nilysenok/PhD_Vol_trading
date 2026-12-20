"""Symmetric counterfactual removal of labels, diagnostics only. B and X stay fixed."""
from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np
import pandas as pd
from .contrast import HERE,SOURCE,put
from . import issue,verify_influence
from ..fundamental_2133 import inputs,joint,limits,extend,verify_extend
from ..waves_1634 import screen,bank
from ..series_844_883 import verify
from ..waves_884.experiment import compare,record

OUT=HERE/'sensitivity'
KEYS=('full_2016','T2019_2018')
HH=(1,5,22)
ref=bank.ref
digest=issue.digest


def labels(key):
    qs=pd.period_range('2014Q4',str(int(key[-4:])-1)+'Q4',freq='Q')
    return [str(d) for d in qs]+['2014-12-16']


def masses(train,label,arm):
    b,x,y,v=train
    w=joint.weights(y,v,arm)
    if 'Q' in label:
        quarter=pd.Period(label,freq='Q')
        mask=(v>=np.datetime64(str(quarter.start_time.date())))&(v<=np.datetime64(str(quarter.end_time.date())))
    else:
        mask=v==np.datetime64(label)
    mask&=w>0
    f=np.where(mask,0.,w)
    assert (f.sum(0)>0).all() and mask.any()
    m=f*((w>0).sum(0)/(f>0).sum(0))
    n=joint.weights(np.where(mask,0,y),v,arm)
    np.testing.assert_allclose(m.sum(0),w.sum(0),rtol=1.e-12)
    return w,mask,(f,m,n)


def bounds(db,data,write):
    screen.DATA=db,bank.score.controls(bank.source.OLD)[0]
    rows=[]
    for key in KEYS:
        b,x,y,v=train=inputs.training(data,key,0)
        base,query=data[key][0][:2]
        t=extend.extend(base,query,1,0)
        r=np.where(y>0,y/b[...,None],1.)
        q=r-1.-np.log(r)
        # A feasible witness for the smallest relaxed ball works for all larger ones.
        radii=[np.ceil(np.sqrt(2*(ww*q).sum()))+1 for arm in (0,4)
               for lab in labels(key) for ww in masses(train,lab,arm)[2]]
        for h in HH:
            d=db[key+'_'+str(h)]
            wt,_,bench,ok,_=screen.reference(d)
            lo,hi=limits.tangent(t[ok],d['y'][ok]/base[ok],wt[ok],min(radii),bench)
            rows.append(dict(key=key,h=h,cases=len(radii),min_radius=min(radii),
                             max_radius=max(radii),lower=lo,upper=hi))
            assert lo<0 and hi<0,rows[-1]
    assert sum(x['cases'] for x in rows)==360
    put('sensitivity_bounds',pd.DataFrame(rows),write)


def solve(job):
    key,model,arm,beta,train,test,independent,other,label=job
    base,x=test
    t=extend.extend(*test,1,0)
    z=verify_extend.extend(*other,1,0)
    b,_,y,_=train
    X=extend.extend(*train[:2],1,0).reshape(-1,47)
    ratio=(np.maximum(y,0)/b[...,None]).reshape(-1,22)
    w,mask,schemes=masses(train,label,arm)
    W=w.reshape(-1,22)
    curv=W*ratio*np.exp(-np.dot(X,beta.T))
    rhs=np.dot(((W-curv)*mask.reshape(-1,22)).T,X)
    derivative=joint.solve(*joint.operator(47,arm),X,curv,rhs)
    coef=np.stack([joint.fit(X,ratio,wt.reshape(-1,22),arm) for wt in schemes])
    alt,diff=verify_influence.solve(independent,label)
    errors=dict(max_coef=float(abs(coef-alt).max()),max_slope=float(abs(derivative-diff).max()))
    assert max(errors.values())<1.e-9
    idx=[h-1 for h in HH]
    a=base[None,:,:,None]*np.exp(np.einsum('tij,mhj->mtih',t,coef[:,idx]))
    c=np.stack([other[0][...,None]*np.exp(np.dot(z,f[idx].T)) for f in alt])
    errors['max_pred']=max(compare(a,c,(key,model,label)))
    slope=np.einsum('tij,hj->tih',t,derivative[idx])
    np.testing.assert_allclose(slope,np.dot(z,diff[idx].T),atol=1.e-10,rtol=1.e-10)
    seal=dict(coef=digest(coef),derivative=digest(derivative),count=int(mask.sum()),
              masses=[float(w.sum()) for w in schemes],**errors)
    return key,model,label,a,c,slope,seal


def prepare():
    names=['RELEASE.md','influence.py','verify_influence.py','sensitivity_bounds.csv','result/RECEIPT.json',
           'issue.py','../fundamental_2133/limits.py','../fundamental_2133/result/RECEIPT.json']
    meta=dict(code=issue.manifest(names),before=304193,scope='sensitivity only')
    issue.intent()
    receipt=bank.read(issue.OUT/'RECEIPT.json')
    assert receipt['completed'] and receipt['counter_after']==meta['before']
    for name,value in receipt['outputs'].items():
        assert ref.digest(issue.OUT/name)==value
    db,data=inputs.build()
    bounds(db,data,False)
    previous=bank.read(SOURCE/'result/LOCK.json')
    jobs=[]
    forecasts={}
    with np.load(SOURCE/'result/parameters.npz',allow_pickle=False) as reg:
        for key in KEYS:
            packs=[inputs.training(data,key,i) for i in (0,1)]
            test=[data[key][i][:2] for i in (0,1)]
            for model,arm in ((2134,0),(2142,4)):
                beta=reg[key+'_'+str(model)]
                obj=verify_influence.prepare(packs[1],arm,beta)
                p=test[0][0][...,None]*np.exp(np.einsum('tij,hj->tih',extend.extend(*test[0],1,0),beta))
                for h in HH:
                    k=key+'_'+str(h)
                    assert digest(p[:,:,h-1])==previous[k]['forecasts'][str(model)]
                    assert digest(db[k]['y'])==previous[k]['labels']
                    assert digest(db[k]['v'].astype('int64'))==previous[k]['dates']
                    forecasts[k,model]=p[:,:,h-1]
                jobs += [(key,model,arm,beta,packs[0],test[0],obj,test[1],label) for label in labels(key)]
    lock,store={},[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for key,model,label,a,c,slope,seal in pool.map(solve,jobs):
            title=f'{key}_{model}_{label}'
            print('locked',title,seal['max_pred'],flush=True)
            codes={}
            for j,h in enumerate(HH):
                k=key+'_'+str(h)
                for i,scheme in enumerate('FMN'):
                    name=scheme+str(h)
                    codes[name]=digest(a[i,:,:,j])
                    store.append((title,name,k,model,label,scheme,h,a[i,:,:,j],c[i,:,:,j],slope[:,:,j]))
            lock[title]=dict(**seal,forecasts=codes)
    assert len(lock)==40 and len(store)==360
    return meta,lock,store,forecasts,db


def execute(folder,pack):
    meta,lock,store,forecasts,db=pack
    folder.mkdir(exist_ok=False)
    ref.store(folder/'INTENT.json',meta)
    ref.store(folder/'LOCK.json',lock)
    assert bank.read(folder/'LOCK.json')==lock
    rows=[]
    count=meta['before']
    maxerr=0.
    try:
        with (folder/'EXPOSURE.jsonl').open('x') as stream:
            for title,name,k,model,label,scheme,h,a,c,slope in store:
                code=lock[title]['forecasts'][name]
                assert digest(a)==code
                count+=1
                record(stream,dict(key=title,name=name,count=count,forecast=code))
                d=db[k]
                y=d['y']
                base=forecasts[k,model]
                valid=y>0
                wt=valid/(17*valid.sum(0))
                tail=y>2*d['V'][bank.N.index('L_J')]
                q,m=bank.score.metrics(y,a)
                q0,old=bank.score.metrics(y,base)
                actual=np.array([[m[col] for col in bank.score.METRICS]])
                maxerr=max(maxerr,*bank.score.differences(actual,verify.metrics(c[None],y)))
                delta=(q-q0)*wt
                assert abs(delta.sum()-m['loss']+old['loss'])<1.e-12
                rows.append(dict(year=k.split('_')[1],model=model,h=h,removed=label,scheme=scheme,
                                 base=old['loss'],loss=m['loss'],delta=delta.sum(),rmse=m['rmse'],mae=m['mae'],
                                 tail=delta[tail].sum(),rest=delta[~tail].sum(),
                                 geo=np.exp((wt*np.log(a/base)).sum()),better=int((delta.sum(0)<0).sum()),
                                 slope_F=(wt*(1-y/base)*slope).sum()))
        assert count==304553
        bank.score.write(folder/'effect.csv',rows)
        stats=dict(completed=True,counter_before=meta['before'],counter_after=count,main=0,auxiliary=len(rows),
                   panels=0,final_admission=False,max_metric=maxerr,
                   **{n:max(x[n] for x in lock.values()) for n in ('max_pred','max_coef','max_slope')})
        ref.store(folder/'RECEIPT.json',dict(**stats,outputs={p.name:ref.digest(p) for p in folder.iterdir()}))
        print(stats)
    except BaseException as e:
        ref.store(folder/'STOP.json',dict(counter=count,reason=repr(e)))
        raise


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--bounds'],['--dev'],['--replay'])
    if sys.argv[1]=='--bounds':
        bounds(*inputs.build(),True)
    elif sys.argv[1]=='--dev':
        assert not OUT.exists()
        execute(OUT,prepare())
    else:
        issue.replay(OUT,execute,prepare())

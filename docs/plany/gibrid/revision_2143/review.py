"""Paired effects on already issued forecasts. No selection, development blocks only."""
import sys
import numpy as np
import pandas as pd
from .contrast import SOURCE,HERE,signed,put,matrices
from . import issue,laws
from ..fundamental_2133 import inputs,joint,extend
from ..waves_1634 import bank
from ..waves_884.stress import blocks

PAIRS=((2147,2149),(2147,2151),(2147,2152),(2147,2153),
       (2142,2144),(2146,2140),(2144,2140),(2142,2146),(2145,2142))
H=(1,5,22)
YEARS=('full_2016','T2019_2018')


def distribution(data):
    for key in data:
        if '2014' in key:
            continue
        _,_,y,v=inputs.training(data,key,0)
        valid=y>0
        for num in (2140,2142,2144,2145,2146):
            w=joint.weights(y,v,3 if num==2140 else 4) if num<=2142 else laws.weights(y,v,num)
            masses=w.sum((0,1))
            rows=w[valid]
            codes,idx=np.unique(v[valid],return_inverse=True)
            tot=np.bincount(idx,rows)
            for i,share in enumerate(masses/masses.sum()):
                yield dict(key=key,num=num,h=i+1,mass=masses[i],share=share,total=masses.sum(),
                           ess_dates=tot.sum()**2/np.dot(tot,tot),q4=tot[codes<np.datetime64('2015')].sum()/tot.sum())


def score(key,data,db,archive):
    locks=[bank.read(root/'LOCK.json') for root in (SOURCE/'result',issue.OUT)]
    base,x=data[key][0][:2]
    design=extend.extend(base,x,1,0)
    with np.load(SOURCE/'result/parameters.npz',allow_pickle=False) as reg:
        old={i:base[...,None]*np.exp(np.einsum('tij,hj->tih',design,reg[f'{key}_{i}']))
             for i in [2134,2140,2142]}
    _,new,_,_,_=issue.issue((key,data))
    daily={}
    for j,h in enumerate(H):
        k=key+'_'+str(h)
        y=db[k]['y']
        valid=y>0
        ok=valid[:,0]
        v=db[k]['v'][ok]
        assert (valid==ok[:,None]).all() and (v==v[:,:1]).all() and (np.diff(v[:,0].astype(int))>0).all()
        assert issue.digest(y)==locks[0][k]['labels']==locks[1][k]['labels']
        assert issue.digest(db[k]['v'].astype('int64'))==locks[0][k]['dates']==locks[1][k]['dates']
        dates=v[:,0]
        p=dict(zip(issue.NUM,new[j]))
        p.update({i:m[:,:,h-1] for i,m in old.items()})
        loss={}
        for i,m in p.items():
            assert issue.digest(m)==locks[int(i>2143)][k]['forecasts'][str(i)]
            z=y[ok]/m[ok]
            loss[i]=z-1.-np.log(z)
            assert abs(loss[i].mean()-archive.loc[(i,key[-4:],h),'loss'])<1.e-12
        diff=np.stack([loss[a]-loss[b] for a,b in PAIRS])
        daily[h]=(dates,diff)
    return daily


def contrasts(year,daily):
    union=np.unique(np.concatenate([t[0] for t in daily.values()]))
    rng=np.random.default_rng(int(year)+2153)
    y=np.zeros((len(union),len(PAIRS),3))
    mask=np.zeros((len(union),3))
    names=np.zeros((len(PAIRS),3,17))
    for j,h in enumerate(H):
        dates,x=daily[h]
        i=np.searchsorted(union,dates)
        mask[i,j]=1
        y[i,:,j]=x.mean(2).T
        names[:,j]=x.mean(1)
    def mean(a):
        return np.concatenate([a,a.mean(-1,keepdims=True)],axis=-1)
    center=mean(y.sum(0)/mask.sum(0))
    breadth=(mean(names.transpose(0,2,1))<0).sum(1)
    for length in (5,22,44):
        w=blocks(len(union),length,rng)
        den=np.dot(w,mask)
        assert den.min()>0
        raw=np.dot(w,y.reshape(len(union),-1)).reshape(4096,len(PAIRS),3)/den[:,None,:]
        shifts=mean(raw)-center
        se=shifts.std(0,ddof=1)
        assert se.min()>0
        z=np.max(abs(shifts)/se,axis=(1,2))
        cutoff=np.quantile(z,1-.05/6,method='higher')
        for i,(a,b) in enumerate(PAIRS):
            for j,h in enumerate((*H,0)):
                d=center[i,j]
                red=se[i,j]*cutoff
                yield dict(year=year,length=length,first=a,base=b,h=h,delta=d,
                           better=breadth[i,j],se=se[i,j],cutoff=cutoff,lo=d-red,hi=d+red)


def history(new,prior):
    for num in issue.NUM:
        m=new.loc[num].sort_index()
        assert list(m.index)==[(y,h) for y in ('2016','2018') for h in H]
        def beats(k):
            return (prior[k][:1290]+1.e-12<m[k].to_numpy()).all(1)
        yield dict(num=num,loss=beats('loss').sum(),level=beats('level').sum(),
                   profile=beats('profile').sum(),both=(beats('level')&beats('profile')).sum(),
                   tail22=(prior['tail'][:1290,[2,5]]>m['tail'].to_numpy()[[2,5]]+1.e-12).all(1).sum())


def main(write):
    issue.intent()
    db,data=inputs.build()
    keys=['round','block','h']
    new=signed(issue.OUT).set_index(keys).sort_index()
    old=signed(SOURCE/'result').set_index(keys)
    archive=pd.concat([old,new]).sort_index()
    diag=[]
    for key in YEARS:
        daily=score(key,data,db,archive)
        diag.extend(contrasts(key[-4:],daily))
    effects=pd.DataFrame(diag)
    for (a,b,year,h),g in effects.groupby(['first','base','year','h']):
        diff=archive.loc[a,year,:].loss.to_numpy()-archive.loc[b,year,:].loss.to_numpy()
        value=diff[H.index(h)] if h else diff.mean()
        assert abs(g.delta.mean()-value)<1.e-12
    put('effects',effects,write)
    put('distribution',pd.DataFrame(distribution(data)),write)
    put('archive_new',pd.DataFrame(history(new,matrices())),write)
    print('PASS 2 years × 36 paired effects × 3 lengths, 4096 synchronized samples per length')


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    main(bool(sys.argv[1:]))

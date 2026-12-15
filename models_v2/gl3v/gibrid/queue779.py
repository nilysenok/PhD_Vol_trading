"""K782. Signed influence at the forecast origin, receipt and target."""
from math import lcm
import numpy as np
from . import queue778 as inp
from .queue776 import ratio
from .queue759 import UNIT as U

KEYS=inp.KEYS+('DM','DI','DL')
S=lcm(*range(1,22))**2


def extremes(terms,total,price,scale):
    assert isinstance(total,int)
    lo=total-min(0,min(terms))
    hi=total-max(0,max(terms))
    sign=int(2*hi>price)-int(2*lo< -price)
    return dict(min=hi/scale,max=lo/scale,abs=sum(map(abs,terms))/scale,
                days=sum(v!=0 for v in terms),sign=sign)


def summary(rec,tgt,fields,scale):
    g,X,A,n,active,errors=fields
    c=[a+b for a,b in zip(rec,tgt)]
    assert sum(rec)==sum(tgt)==g and sum(c)==2*g
    assert 0<=X<=A
    result=dict(n=n,active=active,sum_e=errors,G=g/scale,absx=X*U/scale,absa=A*U/scale,bound=A/(2*scale))
    for k,j in zip('RTC',(rec,tgt,c)):
        result.update({k+'_'+a:v for a,v in extremes(j,g,A,scale).items()})
    return result


def collect(axis,times,w,signals,obs,y,v,xp):
    count=(y>0).sum(0).tolist()
    assert min(count)>0
    size=(len(axis),len(count),len(KEYS))
    rec=np.zeros(size,dtype=object)
    tgt=np.zeros_like(rec)
    stats=np.zeros((6,*size[1:]),dtype=object)
    base=lcm(*count)
    scale=16*U*U*len(count)*base*S
    for j,s in enumerate(times):
        use=np.flatnonzero(y[j]>0)
        if not len(use):
            continue
        t=axis.searchsorted(v[j,use])
        if (t<=s).any() or (t>=len(axis)).any() or not (axis[t]==v[j,use]).all():
            raise ValueError('target')
        errors=[ratio(y[j,i],xp[j,i])-U for i in use]
        stats[3,use,:]+=1
        stats[5,use,:]+=np.array(errors,dtype=object)[:,None]
        o,p=inp.lookup(w[j])
        idx=np.concatenate((o,p))
        if (idx>=s).any() or (idx<0).any() or len(set(idx.tolist()))!=len(idx):
            raise ValueError('receipt')
        if not len(o) or not len(p):
            assert not obs[j].any()
            continue
        stats[4,use,:]+=1
        coef=[(base//count[i])*(S//(len(o)*len(p))) for i in use]
        factors=np.array(coef,dtype=object)[:,None]
        mult=factors*np.array(errors,dtype=object)[:,None]
        six=inp.terms(signals,o,p)[:,use,:]
        assert np.max(abs(six))<2**62
        a=np.concatenate((six,six[:,:,:3]-six[:,:,3:]),axis=2).astype(object)
        prev=obs[j,use,:,0].astype(object)
        x=np.column_stack([prev,prev[:,:3]-prev[:,3:]])
        assert np.array_equal(a.sum(0),x)
        stats[0,use,:]+=mult*x
        stats[1,use,:]+=factors*abs(x)
        stats[2,use,:]+=factors*abs(a).sum(0)
        rec[idx[:,None],use[None,:],:]+=mult*a
        tgt[t,use,:]+=mult*x
    for arr in (rec,tgt,stats[:1]):
        assert np.array_equal(arr[...,:3]-arr[...,3:6],arr[...,6:])
    return rec,tgt,stats,scale


def records(names,*args):
    rec,tgt,stats,scale=collect(*args)
    for k,signal in enumerate(KEYS):
        for i,name in enumerate(names+['ALL']):
            def values(a):
                row=a[:,i,k] if i<len(names) else a[:,:,k].sum(1)
                return row.tolist()
            yield dict(signal=signal,ticker=name,
                       **summary(values(rec),values(tgt),values(stats),scale))


def gates(data):
    for (tag,h,signal),a in data.groupby(['branch','h','signal']):
        b=a[a.ticker=='ALL']
        inside=b.block.str.contains('Q')
        names=a[~a.block.str.contains('Q')&(a.ticker!='ALL')]
        assert len(names)==17
        for role in 'RTC':
            key=role+'_sign'
            pos=(b.loc[inside,key]==1).sum()
            neg=(b.loc[inside,key]==-1).sum()
            outer=int(b.loc[~inside,key].item())
            npos=(names[key]==1).sum()
            nneg=(names[key]==-1).sum()
            good=outer!=0 and (pos if outer==1 else neg)*4>=3*inside.sum() and (npos if outer==1 else nneg)>=9
            yield dict(branch=tag,h=h,signal=signal,role=role,pos=pos,neg=neg,outer=outer,
                       npos=npos,nneg=nneg,passed=outer if good else 0)

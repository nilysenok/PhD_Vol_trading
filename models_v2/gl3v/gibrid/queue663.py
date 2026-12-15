"""K666. Timing of response across three distinct closing marks."""
from functools import lru_cache
import numpy as np
import pandas as pd
from . import queue661 as parent
from .queue662 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    BREAK,split,ready,sample,merged,prepare,apply,contrast,cosine,pack19,clock,scales,median)


def curves(u,sig):
    r,z,w=np.moveaxis(u,-1,0)
    def ratio(a,b):
        return a/np.where(b>0.,b,1.)
    def phi(a):
        return ratio(a,sig+abs(a))
    q=r*r+z*z+w*w
    return np.stack((phi(r),phi(r+z),phi(r+z+w),ratio(w*w-r*r,q),
                     ratio(abs(w)-abs(r),abs(r)+abs(z)+abs(w)),ratio(z*z+w*w,q)),axis=-1)


def signals(raw,times,ok):
    keep=(ok[:,:,None]&ok[:,None,:]&~np.eye(ok.shape[1],dtype=bool)
          &(times[:,:,None,:]==times[:,None,:,:]).all(axis=-1))
    n=keep.sum(axis=-1)
    go=n>=8
    mask=(keep*(1<<np.arange(ok.shape[1]))).sum(axis=-1)
    x,y,z,t,q,f=np.moveaxis(raw,-1,0)
    m1,m2,m3,mt,mq,mf=(median(v,keep,n) for v in (x,y,z,t,q,f))
    a,b,c=x-m1,y-m2,z-m3
    def k(x,y,z):
        return .5*abs(2.*y-x-z)
    groups=((a*a-c*c,a*a-(z-m1)**2,a*a,c*c,a*a-b*b,b*b-c*c),
            (k(a,b,c),k(a,y-m1,z-m1),k(x,y,z),k(m1,m2,m3),abs(b),abs(a-c)),
            (t-mt,q-mq,t,mt,abs(t-mt),f-mf))
    features=np.zeros((*ok.shape,62))
    for j,row in enumerate(groups):
        start=26+12*j
        features[go,start:start+6]=np.stack(row,axis=-1)[go]
        features[go,start+6:start+12]=1.
    details=np.stack((x,y,z,m1,m2,m3,a,b,c,t,mt,q,mq,f,mf),axis=-1)
    graph=np.concatenate((times,np.stack((n,mask,go),axis=-1),
                          np.where(go[:,:,None],details,0.)),axis=-1)
    return features,graph


def compute(axis,sources,names):
    times=clock(axis,sources)
    _,info=parent.measure(parent.grid(axis,sources),axis,names)
    sig=scales(info,times,axis,names)
    ok=(info[:,:,9]>0.)&(sig>0.)
    return signals(curves(info[:,:,[6,7,8]],sig),times,ok)


def assemble(axis,sources,names):
    return sources,compute(axis,sources,names),set()


@lru_cache(maxsize=2)
def panel_data(end):
    panel,axis,(_,sources)=parent.panel_data(end)
    return panel,axis,assemble(axis,sources,sorted(panel.ticker.unique()))


def extract(axis,raw,names,days,cut,h):
    sources,arrays,checked=raw
    ix=axis.searchsorted(days)-1
    if (ix<0).any() or (axis[ix]>=days).any() or days[0]<cut:
        raise ValueError('history')
    for j in (0,-1):
        stop=ix[j]+1
        if stop not in checked:
            clipped=[tuple(v[:t[0].searchsorted(days[j])].copy() for v in t) for t in sources]
            other=compute(axis[:stop].copy(),clipped,names)
            for x,y in zip(arrays,other):
                np.testing.assert_array_equal(x[:stop],y)
            checked.add(stop)
    return arrays[0][ix],axis[ix],arrays[1][ix],None


def describe(tag,block,names,days,axis,net):
    fields='prior start n mask ready X Y Z m1 m2 m3 alpha beta gamma T medT Q medQ F medF'.split()
    for s,record in zip(days,net):
        for ticker,values in zip(names,record):
            yield dict(branch=tag,block=block,s=str(s),ticker=ticker,**dict(zip(fields,values)))


def diagnostics(tag,block,features):
    for j,key in enumerate(CHANNELS):
        ok=ready(features,j)
        for k,m in enumerate(MODES):
            col=features[ok,26+j*12+k]
            yield dict(branch=tag,block=block,rule=key+m,rows=len(col),
                       nonzero=np.count_nonzero(col),span=np.ptp(col) if len(col) else 0.)


def confirm(tag,yr,panel,axis,raw,blocks,path):
    names=sorted(panel.ticker.unique())
    rows=[]
    for b in blocks:
        cut,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        days=axis[(axis>=cut)&(axis<=end)]
        _,_,net,_=extract(axis,raw,names,days,cut,1)
        rows.extend(describe(tag,str(b),names,days,axis,net))
    fields='branch block s ticker prior start n mask ready'.split()
    old=pd.read_csv(path,dtype={'block':str},keep_default_na=False)[fields]
    cur=pd.DataFrame(rows)[fields]
    pd.testing.assert_frame_equal(cur,old[old.branch==tag].reset_index(drop=True),check_exact=True)

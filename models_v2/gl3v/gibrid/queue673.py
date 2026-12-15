"""K676. Crossings of the original reference at one future session."""
from functools import lru_cache
import numpy as np
from .screen591 import source
from .queue664 import indicators
from .queue660 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    BREAK,split,ready,sample,merged,prepare,apply,contrast,cosine,pack19)


from .queue671 import states, describe
from .screen670 import prices, digest, PRIOR
import pandas as pd


def pairs(arrays,axis,i,name,end,H):
    X,N,I,J,has,ok=arrays
    z=np.flatnonzero(has[:end,i])
    if len(z)<=H:
        return np.zeros(0),np.zeros(0),np.zeros(0,int)
    q=X[z,i]
    good=(q>0.)&~((name=='IRAO')&(axis[z]==BREAK))
    use=ok[z[:-H],i]&np.lib.stride_tricks.sliding_window_view(good,H+1).all(axis=1)
    t=z[:-H][use]
    f=z[H:][use]
    base=N[t,i]
    x=(X[t,i]-base)/(X[t,i]+base)
    y=X[f,i]/base
    j=(22*X[f,i].astype(np.int64)>np.rint(22*base).astype(np.int64)).astype(int)
    return x,y,j


def summary(x,y,j):
    cells=np.bincount(2*(x>0)+j,minlength=4)
    row=dict(zip(('n00','n01','n10','n11'),cells))
    for k,take in enumerate((x<0,x>0)):
        row['spread'+str(k)]=np.ptp(abs(x[take])) if take.any() else 0.
    if min(cells)>0 and min(row['spread0'],row['spread1'])>1.e-12:
        p=j.mean()
        lo,hi=[y[j==k].mean() for k in range(2)]
        row.update(p=p,m0=lo,m1=hi,mu=(1.-p)*lo+p*hi)
    return row


def pieces(r,P,M0,M1):
    p,lo,hi,mu=(r[k] for k in ('p','m0','m1','mu'))
    if not ((P>0.)&(P<1.)&(M0>0.)&(M0<=1.)&(M1>1.)).all():
        raise ValueError('sides')
    dp,a,b=P-p,M0-lo,M1-hi
    parts=np.column_stack([dp*(hi-lo),(1.-p)*a+p*b,dp*(b-a)])/mu
    target=((1.-P)*M0+P*M1)/mu-1.
    np.testing.assert_allclose(parts.sum(axis=1),target,atol=1.e-11,rtol=1.e-10)
    return parts,float(abs(parts.sum(axis=1)-target).max(initial=0.))


def smooth(x,y,j,r,a,mode):
    if mode=='C':
        k=(np.sign(a[:,None])==np.sign(x)).astype(float)
    elif mode=='U':
        k=1.-abs(abs(a[:,None])-abs(x))/2.
    elif mode=='R':
        k=1.-abs(a[:,None]-x)/2.
    else:
        raise ValueError(mode)
    def average(w,b,center):
        return ((w*b).sum(axis=1)+22.*center)/(w.sum(axis=1)+22.)
    p=average(k,j,r['p'])
    z=[average(k[:,j==v],y[j==v],r['m'+str(v)]) for v in range(2)]
    return pieces(r,p,*z)


class History:
    def __init__(self,panel,axis,names):
        self.names=names
        self.arrays=states(panel,axis,names)
        self.xp={}
        self.fits={}
        self.law={}
        months=axis.astype('datetime64[M]').astype(int)
        for q in np.unique(months[axis>=np.datetime64('2015-01-01')]//3):
            idx=np.flatnonzero(months//3==q)
            for stop in (idx[0],idx[-1]):
                clipped=panel.loc[panel.date<axis[stop]].copy()
                prefix=states(clipped,axis[:stop],names)
                for x,y in zip(prefix,self.arrays):
                    np.testing.assert_array_equal(x,y[:stop])
                for h in (1,5,22):
                    group=[]
                    for i,name in enumerate(names):
                        left=pairs(prefix,axis[:stop],i,name,stop,h+1)
                        right=pairs(self.arrays,axis,i,name,stop,h+1)
                        for x,y in zip(left,right):
                            np.testing.assert_array_equal(x,y)
                        if stop==idx[0]:
                            group.append((*left,summary(*left)))
                    if stop==idx[0]:
                        self.fits[stop,h]=group

    def anchor(self,h,days):
        issued,xp=self.xp[h,days[0]]
        n=len(days)
        if not np.array_equal(days,issued[:n]) or xp.shape!=(len(issued),17) or not (xp[:n]>0.).all():
            raise ValueError('XP date')
        return xp[:n]


@lru_cache(maxsize=2)
def panel_data(end):
    tag={'2016-12-31':'full','2018-12-31':'T2019'}[end]
    panel=source(end)
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    raw=History(panel,axis,sorted(panel.ticker.unique()))
    ref=pd.read_csv(PRIOR/'dates.csv',dtype={'block':str}).set_index(['branch','block']).sort_index()
    for (b,h),mat in prices(tag).items():
        days=ref.loc[(tag,b),'s'].to_numpy('datetime64[D]')
        period=pd.Period(b,freq='Q' if 'Q' in b else 'Y')
        a,z=np.datetime64(period.start_time,'D'),np.datetime64(period.end_time,'D')
        np.testing.assert_array_equal(days,axis[(axis>=a)&(axis<=z)])
        raw.xp[h,days[0]]=days,mat
    return panel,axis,raw


def extract(axis,raw,names,days,cut,h):
    ix=axis.searchsorted(days)-1
    if (ix<0).any() or (axis[ix]>=days).any() or days[0]<cut or names!=raw.names:
        raise ValueError('history')
    stop=axis.searchsorted(cut)
    group=raw.fits[stop,h]
    X,N,I,J,has,ok=(a[ix] for a in raw.arrays)
    m=min(r[k] for *_,r in group for k in ('n00','n01','n10','n11'))
    if any('p' not in r for *_,r in group):
        m=0
    ready_now=ok&(m>0)
    out=np.zeros((*ok.shape,62))
    xp=raw.anchor(h,days)
    records=[]
    for i,(x,y,j,r) in enumerate(group):
        row=r.copy()
        row.update(ready=0,error=0.)
        records.append(row)
        if m==0:
            continue
        take=ready_now[:,i]
        a=(X[take,i]-N[take,i])/(X[take,i]+N[take,i])
        vals=np.zeros((len(a),3,6))
        w=np.log(xp[take,i]*1.e12/N[take,i])
        vals[:,:,1:4]=np.column_stack([w,a,abs(a)])[:,None]
        for k,mode in ((0,'R'),(4,'U'),(5,'C')):
            vals[:,:,k],err=smooth(x,y,j,r,a,mode)
            if k==0:
                row.update(ready=take.sum(),error=err)
        for v in range(3):
            pos=26+12*v
            out[take,i,pos:pos+6]=vals[:,v]
            out[take,i,pos+6:pos+12]=1.
    raw.law[stop,h]=records
    return out,axis[ix],(axis[ix],X,N,I,J,ready_now),int(m)

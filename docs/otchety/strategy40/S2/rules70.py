"""Only fully observed past pairs feed each estimate."""
import numpy as np
from market import residuals

PAIRS=[(k,'D',0.) for k in 'ABC']
GROUPS=[tuple('ABCD')]


def scores(x,m):
    scores={k:np.full_like(x,np.nan) for k in 'ABCD'}
    for j in range(x.shape[1]):
        t=np.flatnonzero(np.isfinite(x[:,j]+m))
        if len(t)<61:
            continue
        w=np.lib.stride_tricks.sliding_window_view(t,61)
        w=w[w[:,-1]-w[:,0]<=120]
        d,past=w[:,-1],w[:,:60]
        a,b=x[past,j],m[past]
        now=m[d]
        norm=(b*b).sum(1)
        slope=(a*b).sum(1)/np.where(norm>0,norm,np.nan)
        rank=(b<now[:,None]).sum(1).clip(max=59)
        at=np.sort(a,axis=1)[np.arange(len(d)),rank]
        ids=np.argsort(abs(b-now[:,None]),kind='stable',axis=1)[:,:7]
        near=np.median(np.take_along_axis(a,ids,axis=1),axis=1)
        for key,pred in zip('ABCD',(slope*now,at,near,now)):
            scores[key][d,j]=x[d,j]-pred
    return scores


def rules(p):
    x=np.log(p.close[:,:,2]/p.open[:,:,1])
    x[~p.present[:,:,1:3].all(2)]=np.nan
    m=np.log(p.market[:,2,3]/p.market[:,1,0])
    m[~np.isfinite(p.market[:,1:3,0]).all(1)]=np.nan
    return residuals(p,scores(x,m),np.isfinite(x),x<0,3,9)


def attribution(p,books):
    out={}
    for k,b in books.items():
        f=b[b['q']>0]
        d=f['day']+p.first
        r=p.market[d,f['sell'],0]/p.market[d,f['buy'],0]-1
        good=np.isfinite(r)
        out[k]=dict(missing=(~good).sum(),raw=f['net'][good].sum()/100,
                    residual=(f['net'][good]-r[good]*f['debit'][good]).sum()/100)
    return out

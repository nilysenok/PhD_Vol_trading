"""K802. Distance and within-age covariance of adjacent intraday moves."""
from fractions import Fraction
import numpy as np
from scipy.special import ndtr
from . import queue798 as old,queue762 as grid

H=(1,5,22)


def measure(bars,d):
    all_days,x,_=grid.price_grid(bars)
    j=all_days.searchsorted(d)
    np.testing.assert_array_equal(all_days[j],d)
    x=x[j]
    ok=x!=grid.NA
    r=np.where(ok,x,0)
    assert np.max(abs(r),initial=0)<2**51
    day=np.stack([ok.sum(1),r.sum(1)],axis=-1)
    day[d==old.BAD]=0
    return day


def query(d,day,s):
    j=d.searchsorted(s)[:,None]+np.arange(-22,0)
    ok=j[:,0]>=0
    x=np.zeros((len(s),44),dtype='<i8')
    if ok.any():
        i=j[ok]
        assert (d[i[:,-1]]<s[ok]).all()
        w=day[i]
        w[~(w[:,:,0]>0).all(axis=1)]=0
        x[ok]=w.transpose(0,2,1).reshape(len(i),44)
    return x


def final(d,price,s):
    out=[]
    for end in d.searchsorted(s):
        assert end>=22
        v=Fraction(1)
        for x,y in price[end-22:end]:
            v*=Fraction(y)/Fraction(x)
        out.append(int(v>1)-int(v<1))
    return np.array(out)


def weight(z,h):
    def kernel(x):
        return 2*(ndtr(-x/np.sqrt(h+1))-ndtr(-x/np.sqrt(h)))
    maximum=kernel(np.sqrt(h*(h+1)*np.log1p(1/h)))
    w=kernel(z)/maximum
    assert np.all((w>=0)&(w<=1+1.e-12))
    return w


def geometry(x):
    steps=x[:,22:]
    assert np.max(abs(steps),initial=0)<2**57
    p=np.cumsum(steps,axis=1)
    lo=np.minimum.accumulate(p[:,::-1],axis=1)[:,::-1]
    hi=np.maximum.accumulate(p[:,::-1],axis=1)[:,::-1]
    side=(p[:,:-1]<lo[:,1:]).astype(int)-(p[:,:-1]>hi[:,1:]).astype(int)
    a=abs(side)
    codes=((side+1)*3**np.arange(21)).sum(1)
    net=p[:,-1]
    distance=abs(p[:,-1:]-p[:,:-1])
    sums=[sum(t*t for t in row) for row in steps.tolist()]
    assert all(t>0 for t in sums)
    z=distance/np.sqrt(np.asarray(sums,float)[:,None]/22)
    return codes,a,net,z,distance,sums


def age(w,a):
    wc=w.reshape(-1,3,7)
    ac=a.reshape(-1,3,7)
    centered=wc-wc.mean(-1,keepdims=True)
    u,d=[(v*centered).mean((1,2)) for v in (ac,np.roll(ac,1,axis=-1))]
    assert np.max(np.abs([u,d]),initial=0)<=.25+1.e-13
    return u,d


def summarize(x,ref,d,prices,s):
    live=(x[:,22:]!=0).any(1)
    valid=ref[live,3]==1
    x=x[live]
    codes,a,net,z,distance,sums=geometry(x)
    v=ref[live][valid]
    sign=final(d,prices,s[live][valid])
    info=dict(days=len(s),live=len(x),gaps=(x[:,:22]<50).any(1).sum(),both=valid.sum(),
        code=(codes[valid]!=v[:,4]).sum(),length=(a[valid].sum(1)!=v[:,5]).sum(),
        sign=(np.sign(net[valid])!=sign).sum(),extra=(~valid).sum())
    counts=[]
    stats=[]
    for h in H:
        w=weight(z,h)
        u,t=age(w,a)
        near=((w>=.5)&(a==1)).any(1).sum()
        far=sum(any(b and 22*j*j>=h*m for b,j in zip(row,delta))
                for row,delta,m in zip(a.tolist(),distance.tolist(),sums))
        positive=(u>1.e-12).sum()
        negative=(u< -1.e-12).sum()
        changed=(abs(u-t)>1.e-12).sum()
        stats.append(dict(h=h,near=near,far=far,positive=positive,negative=negative,
                       changed=changed,U=u.sum(),D=t.sum(),absU=abs(u).sum(),absD=abs(t).sum()))
        n=len(x)>=22
        b=n and near>0
        counts.append([n,b,b and min(positive,negative,changed)>0])
    return info,stats,np.array(counts,int)

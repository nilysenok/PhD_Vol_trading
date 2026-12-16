"""K814. Interval returns. Never infer the path within a candle."""
import numpy as np
import pandas as pd
from .queue798 import BAD

LABEL='M F E X W DD DU DN UD UU UN ND NU NN'.split()
LATE='D0 D1 D2 D3 U0 U1 U2 U3'.split()


def grid(frame,axis):
    t=frame.timestamp
    if not t.is_monotonic_increasing or t.hasnans or t.duplicated().any():
        raise ValueError('calendar')
    minute=((t-t.dt.normalize())/pd.Timedelta(minutes=1)).to_numpy()
    use=(minute>=600)&(minute<=1100)
    if np.any(minute[use]%10):
        raise ValueError('slot')
    dates=t.to_numpy('datetime64[D]')[use]
    idx=axis.searchsorted(dates)
    valid=idx<len(axis)
    valid[valid]=axis[idx[valid]]==dates[valid]
    out=np.full((len(axis),51,5),np.nan)
    slots=((minute[use][valid]-600)/10).astype(int)
    out[idx[valid],slots]=frame[['open','high','low','close','volume']].to_numpy()[use][valid]
    return out


def classify(a,b,c):
    def ok(x):
        o,h,l,z,_=x.T
        return (np.isfinite(x)&(x>0)).all(1)&(l<=np.minimum(o,z))&(h>=np.maximum(o,z))
    valid=ok(a)&ok(b)&ok(c)
    u,l=a[:,1],a[:,2]
    def side(x):
        return (x>u).astype(int)-(x<l).astype(int)
    def symbol(x):
        down=x[:,2]<l
        up=x[:,1]>u
        return np.select([down&up,down,up],[3,0,1],default=2)
    m,n=symbol(b),symbol(c)
    y,z=side(b[:,3]),side(c[:,3])
    status=np.select([~valid,l==u,side(b[:,0])!=0,
                      (y!=0)|(side(c[:,0])!=0)|(z!=0),(m==3)|(n==3)],
                     [0,1,2,3,4],default=5+3*m+n)
    active=(status>=3)&(m<2)
    r=np.where(active&(y==0),2*m-1,0)
    stage=np.select([y==0,z==0,y==z],[0,1,2],default=3)
    delay=np.where(active,1+4*m+stage,0)
    return np.stack((status,r,delay),axis=-1)


def personal(axis,bars,s):
    if (np.diff(axis)<=np.timedelta64(0,'D')).any():
        raise ValueError('axis')
    choice=axis.searchsorted(s)-1
    out=np.zeros((len(s),49,4),dtype='<i8')
    out[:,:,0]=-1
    use=choice>=0
    d=axis[choice[use]]
    out[use,:,0]=d.astype('i8')[:,None]
    x=grid(bars,np.unique(d))
    x=x[np.unique(d,return_inverse=True)[1]]
    x[d==BAD]=np.nan
    args=[x[:,k:k+49].reshape(-1,5) for k in range(3)]
    out[use,:,1:]=classify(*args).reshape(len(d),49,3)
    return out


def coincident(f):
    day,status,r,_=np.moveaxis(f,-1,0)
    pair=(status>=3)&(np.roll(status,-1,axis=2)>=3)
    result=np.zeros((*pair.shape,4),dtype='<i8')
    for j in range(len(f)):
        for t in np.unique(day[j,:,0]):
            rows=np.flatnonzero(day[j,:,0]==t)
            ok=pair[j,rows]
            peers=ok.sum(0)-ok
            mask=ok&(peers>=9)
            result[j,rows,:,0]=mask
            result[j,rows,:,1]=peers*mask
            for field,z in enumerate([r[j,rows],abs(r[j,rows])],2):
                change=(z-np.roll(z,-1,axis=1))*ok
                result[j,rows,:,field]=mask*z*(change.sum(0)-change)
    return result.sum(axis=2)


def summarize(f,sync):
    o=f[:,:,1]
    t=f[:,:,3]
    counts=[(o==k).sum(1) for k in range(14)]
    late=[(t==k).sum(1) for k in range(1,9)]
    assert np.array_equal(sum(counts),np.full(len(o),o.shape[1]))
    n=sum(counts[5:])
    A=np.minimum.reduce([counts[k] for k in (6,10,11)])
    B=np.minimum.reduce([counts[k] for k in (8,12,7)])
    assert np.all(3*(A+B)<=n)
    slots,peers,signed,unsigned=sync.T
    d0,d1,_,_,u0,u1,_,_=late
    m=d0+d1+u0+u1
    a,b=d0+d1,d1+u1
    delta=m*d1-a*b
    width=np.minimum(a,b)>np.maximum(0,a+b-m)
    assert np.all(width|(delta==0))
    sums=counts+late+[A,B,slots,peers,signed,unsigned]
    fields=LABEL+LATE+'A B slots peers signed unsigned'.split()
    desc=dict(days=len(f),**{k:int(x.sum()) for k,x in zip(fields,sums)})
    keys='on ow op om sn sp sm sd tn tw tp tm'.split()
    flags=[n>0,A+B>0,A>B,A<B,slots>0,signed>0,signed<0,signed!=unsigned,
           m>0,width,delta>0,delta<0]
    desc.update({k:int(x.sum()) for k,x in zip(keys,flags)})
    gates=[desc[k+'n']>=22 and min(desc[k+'p'],desc[k+'m'])>=1 and
           (desc['sd']>0 if k=='s' else desc[k+'w']>=2) for k in 'ost']
    return desc,np.asarray(gates)

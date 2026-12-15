"""K798. Leave-one-out, simultaneous ranks on the same calendar."""
import numpy as np

W=2*np.arange(1,23,dtype=np.int64)-23
V=int(W@W)


def prepare(panel):
    names=sorted(panel.ticker.unique())
    frame=panel.pivot(index='date',columns='ticker',values='rv')[names]
    dates=frame.index.to_numpy('datetime64[D]')
    rv=frame.to_numpy(float).copy()
    rv[dates==np.datetime64('2015-01-20'),names.index('IRAO')]=np.nan
    return names,dates,rv


def rest(a):
    return a.sum(axis=1,keepdims=True)-a


def moments(b):
    u=22*b-b.sum(-1,keepdims=True)
    r=(u*W).sum(-1)
    C=(rest(u)**2).sum(-1)-rest((u*u).sum(-1))
    T=rest(r)
    D=T*T-rest(r*r)
    return r,C,T,D,V*C-D


def features(b,ok):
    b=b.astype('<i8')
    assert (abs(b)<=1).all() and not b[~ok].any()
    q=b.sum(-1)
    r,*real=moments(b)
    rolled=np.stack([np.roll(b[:,i,:],i+1,axis=-1) for i in range(b.shape[1])],axis=1)
    _,*dummy=moments(rolled)
    m=rest(ok)
    f=np.stack([ok,q,r,m,rest(q),rest(q*q)]+real+dummy,axis=-1).astype('<i8')
    f[m<9,4:]=0
    return f


def query(dates,rv,s):
    assert (dates[:-1]<dates[1:]).all()
    ix=dates.searchsorted(s)[:,None]-np.arange(1,24)
    enough=ix[:,-1]>=0
    valid=ix[enough]
    f=np.zeros((len(s),rv.shape[1],14),dtype='<i8')
    if enough.any():
        assert (dates[valid[:,0]]<s[enough]).all()
        z=np.rint(1.e12*rv[valid].transpose(0,2,1))
        ok=np.isfinite(z).all(-1)
        z[~ok]=0
        b=np.sign(z[:,:,:1]-z[:,:,1:])
        f[enough]=features(b,ok)
    return f,np.unique(valid)


def describe(z):
    own=z[:,0]==1
    donors=z[:,3]>=9
    keep=own&donors
    m,A,B,C,T,D,H,c,t,d,h=z[keep,3:].T
    opposite=((D<0)&(H>0))|((D>0)&(H<0))
    return dict(own=own.sum(),donors=donors.sum(),both=keep.sum(),minimum=z[:,3].min(),
        levels=len(set(zip(A,B))),spread=(m*B>A*A).sum(),C=(C!=c).sum(),
        T=(T!=t).sum(),D=(D!=d).sum(),H=(H!=h).sum(),opposite=opposite.sum(),counts=len(set(m)))


def support(d):
    a=d['both']>=22 and d['levels']>=2 and d['spread']>0
    c=a and d['C']>0
    t=c and min(d[k] for k in ('T','D','H'))>0
    return np.array([a,c,t],int)

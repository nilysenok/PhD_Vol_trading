"""K810. Tail, reversal, and simultaneous motion on a complete grid."""
import math
import numpy as np
from .queue762 import NA,price_grid
from .queue798 import BAD

SCALE=10**12
EPS=1.e-12


def nearest(n,d):
    k=math.isqrt(n//d)
    gap=4*n-d*(2*k+1)**2
    return k+int(gap>0 or (gap==0 and k%2))


def keys(row):
    x=[int(r)**2 for r in row]
    q=sum(x)
    return np.array([nearest(a*SCALE*SCALE,q) for a in x],dtype='<i8')


def measure(bars,d):
    dates,grid,_=price_grid(bars)
    j=dates.searchsorted(d)
    np.testing.assert_array_equal(dates[j],d)
    return grid[j]


def personal(d,x,s):
    if (np.diff(d)<=np.timedelta64(0,'D')).any():
        raise ValueError('unordered axis')
    full=(x!=NA).all(1)&(d!=BAD)
    eligible=full&(x!=0).any(1)
    pos=np.flatnonzero(eligible)
    out=np.zeros((len(s),54),dtype='<i8')
    j=d.searchsorted(s)-1
    out[:,0]=-1
    ready=j>=0
    out[ready,0]=d[j[ready]].astype('i8')
    if not len(d):
        return out
    assert (d[j[ready]]<s[ready]).all()
    out[ready&full[j],1]=1
    out[ready&eligible[j],1]=2
    count=pos.searchsorted(j)
    use=ready&eligible[j]&(count>=22)
    if use.any():
        prev=count[use,None]+np.arange(-22,0)
        assert np.all(pos[prev]<j[use,None])
        bank=np.stack([keys(x[a]) for a in pos])
        w=bank[prev].reshape(-1,1100)
        out[use,1]=3
        out[use,2]=np.partition(w,989,axis=1)[:,989]
        out[use,4:]=x[j[use]]
    return out


def marginals(p,N,T):
    n=(p*N).sum(-1)
    t=(p*T).sum(-1)
    a=(p*N*T).sum(-1)
    return n,t,a,a-n*t


def signals(u):
    live=u[:,:,1]==3
    r=u[:,:,4:]
    x=r.astype(float)**2
    q=x.sum(2,keepdims=True)
    p=np.divide(x,q,out=np.zeros_like(x),where=q>0)
    T=np.zeros_like(r,dtype=bool)
    for i,j in zip(*np.where(live)):
        T[i,j]=keys(r[i,j])>u[i,j,2]
    N=r<0
    n,t,a,A=marginals(p,N,T)
    interior=(np.minimum(n,t)-a>EPS)&(a-np.maximum(n+t-1,0)>EPS)
    assert np.all(a>=np.maximum(0,n+t-1)-EPS) and np.all(a<=np.minimum(n,t)+EPS)
    b=N*(T-t[...,None])
    parts=r.shape[:2]+(5,10)
    P=(r>0).reshape(parts).astype(int)
    R=((p*b).reshape(parts)[...,1:-1]*(P[...,2:]-P[...,:-2])).sum((-1,-2))
    match=(u[:,:,None,0]==u[:,None,:,0])&live[:,:,None]&live[:,None,:]
    match &= ~np.eye(live.shape[1],dtype=bool)
    donors=match.sum(2)
    eligible=donors>=9
    B=np.einsum('tij,tjk->tik',match,b)/np.maximum(1,donors[...,None])
    B[~eligible]=0
    c=B.reshape(parts)
    c=c-c.mean(-1,keepdims=True)
    w=(p*N*T).reshape(parts)
    S=(w*c).sum((-1,-2))
    D=(w*np.roll(c,1,axis=-1)).sum((-1,-2))
    return donors,dict(interior=interior,n=n,t=t,a=a,A=A,R=R,S=S,D=D)


def summarize(u,stats):
    x=u[:,1]
    result=dict(days=len(x),missing=sum(x==0),flat=sum(x==1),cold=sum(x==2),
                live=sum(x==3),common=sum(u[:,3]>=9),interior=sum(stats['interior']))
    for k in 'ARS':
        result[k.lower()+'p']=sum(stats[k]>EPS)
        result[k.lower()+'n']=sum(stats[k]<-EPS)
    delta=abs(stats['S']-stats['D'])
    result.update(changed=sum(delta>EPS))
    result.update({k:stats[k].sum() for k in 'ntaARSD'})
    result.update({'abs'+k:abs(stats[k]).sum() for k in 'ARS'})
    result.update(absDiff=delta.sum())
    counts=[result['live']>=22 and result['interior']>0,result['live']>=22,
            result['common']>=22 and result['changed']>0]
    return result,np.array([b and result[k+'p']>0 and result[k+'n']>0
                            for b,k in zip(counts,'ars')],int)

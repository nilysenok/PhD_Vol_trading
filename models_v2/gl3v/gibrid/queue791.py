"""K794. Personal guarantees for fixed directions and their common plane."""
import numpy as np
from .queue746 import support
from .queue773 import effects
from . import queue789 as band

LABELS=('Z','H','C','V','D','M','U','VF','DF','MF','UF')
ORDER='VDMU'
W=np.diag([2.,8.])


def query(d,z,s):
    j=d.searchsorted(s)-1
    out=np.zeros((len(s),4),dtype='<i8')
    source=np.zeros((len(s),23),dtype='datetime64[D]')
    ok=j>=0
    out[ok]=z[j[ok]]
    valid=out[:,0]>0
    assert (j[valid]>=22).all()
    source[valid]=d[j[valid,None]-np.arange(23)]
    assert (source[valid]<s[valid,None]).all()
    return out,source


def transform(raw):
    R=raw[...,2]/1.e9
    C=raw[...,3]/1.e9
    z=np.stack([R,.5*C],axis=-1)/(1+R[...,None])
    assert np.max(abs(z),initial=0.)<=1
    return z


def eligible(history,cut):
    info=support(history,cut)
    if info['days']<22 or info['names']<17:
        return info,0,None
    s,v,i,z,src,rho=map(np.concatenate,zip(*history))
    assert np.all(src<s[:,None])
    varied=int((np.ptp(z,axis=0)>1.e-10).sum())
    return info,varied,(i,z,np.column_stack([src,v]),rho) if varied==2 else None


def hull(A):
    points=sorted(set(map(tuple,A.tolist())))
    def chain(p):
        out=[]
        for x,y in p:
            while len(out)>=2:
                (a,b),(c,d)=out[-2:]
                if (c-a)*(y-b)>(d-b)*(x-a):
                    break
                out.pop()
            out.append((x,y))
        return out
    if len(points)<2:
        return np.array(points)
    return np.array(chain(points)[:-1]+chain(reversed(points))[:-1])


def free(A,K):
    h=hull(A)
    v=np.roll(h,-1,axis=0)
    if len(h)>=3 and np.all(h[:,0]*v[:,1]>=h[:,1]*v[:,0]):
        return np.zeros(2)
    diff=v-h
    inv=np.linalg.inv(K)
    along=np.einsum('ij,kj->ki',inv,diff)
    den=(along*diff).sum(1)
    u=np.divide(-(along*h).sum(1),den,out=np.zeros(len(h)),where=den>0)
    points=h+np.clip(u,0,1)[:,None]*diff
    dirs=np.einsum('ij,kj->ki',inv,points)
    dist=(points*dirs).sum(1)
    j=dist.argmin()
    if dist[j]<=0:
        return np.zeros(2)
    return dirs[j]*min(.5,np.sqrt(5.5/dist[j]))


def straight(A,K,a):
    k=np.einsum('i,ij,j',a,K,a)
    coeff=np.einsum('ij,j->i',A,a)
    delta=max(coeff.min(),0.)+min(coeff.max(),0.)
    limit=np.sqrt(5.5/k)
    return np.array(a)*np.clip(delta/(2*k),-limit,limit)


def reductions(x,index):
    total=x.sum(0)
    drop=np.zeros((int(index.max())+1,)+x.shape[1:])
    np.add.at(drop,index,x[:,None,...])
    return np.concatenate([total[None,...],total-drop])


def estimate(z,days,rho,weights):
    n=len(z)
    if n<22:
        return np.zeros(2),{k:(np.zeros(2),0,0.,0.,0.) for k in LABELS}
    assert (np.diff(days[:,:23],axis=1)<np.timedelta64(0,'D')).all()
    assert (days[:,0]<days[:,23]).all()
    index=np.unique(days,return_inverse=True)[1].reshape(days.shape)
    mean=z.mean(0)
    x=z-mean
    G=np.einsum('ij,ik->jk',x,x)
    K=G+22*W
    A=reductions(x*(1-rho[:,None]),index)
    solutions={}
    for k in LABELS:
        rule=k[0]
        all_only=k.endswith('F')
        grad=A[:1] if all_only else A
        if rule=='U':
            t=free(grad,K)
        else:
            a=[0.,1.] if rule=='C' else [1.,2.*weights[rule]]
            t=straight(grad,K,a)
        if np.linalg.norm(t)<=1.e-14:
            t=np.zeros(2)
        b=np.einsum('ij,j->i',x,t)
        budget=np.einsum('i,ij,j',t,K,t)
        Q=np.einsum('ij,j->i',grad,t).min()-budget
        assert budget<=5.5+1.e-12 and Q>=-1.e-10
        gain=np.log1p(b)-rho*b
        low=gain.sum() if all_only else reductions(gain,index).min()
        assert low>=Q+22*np.einsum('i,ij,j',t,W,t)-1.e-10*max(1.,abs(low))
        solutions[k]=(t,len(grad),Q,low,budget)
    for k in ('U','UF'):
        q=solutions[k][2]
        assert q+1.e-10*max(1.,abs(q))>=max(v[2] for a,v in solutions.items() if a.endswith('F')==k.endswith('F'))
    return mean,solutions


def apply(state,data,xp,names,weights):
    z=transform(data)
    stakes={k:np.zeros_like(xp) for k in LABELS}
    params=[]
    for j,name in enumerate(names):
        if state is None:
            rows=(np.zeros((0,2)),None,None)
        else:
            i,train,days,rho=state
            rows=tuple(a[i==j] for a in (train,days,rho))
        mean,result=estimate(*rows,weights[j])
        held=np.where(data[:,j,:1]>0,z[:,j]-mean,0.)
        for k,(t,masks,q,low,budget) in result.items():
            stakes[k][:,j]=np.einsum('ij,j->i',held,t)
            params.append(dict(ticker=name,rule=k,n=len(rows[0]),masks=masks,
                               t1=t[0],t2=t[1],Q=q,minimum=low,budget=budget))
        for a,b in [('D','Z'),('M','V')]:
            if weights[j][a]==weights[j][b]:
                np.testing.assert_array_equal(stakes[a][:,j],stakes[b][:,j])
    assert max(abs(x).max() for x in stakes.values())<=.5+1.e-12
    return {k:xp/(1.+v) for k,v in stakes.items()},stakes,params


def split(y,xp,a,b):
    live=y>0
    scale=(1./(17*live.sum(0)))
    delta=(np.log1p(a)-np.log1p(b)-(a-b)*(y/xp))*scale
    x=abs(a)>1.e-12
    z=abs(b)>1.e-12
    return dict(zip(('both','only','free','neither'),
                    [delta[live&i].sum() for i in [x&z,x&~z,~x&z,~x&~z]]))

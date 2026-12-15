"""K797. Hierarchical personal responses to a donor-only robust center."""
import numpy as np
from .queue791 import W,transform,query,eligible,reductions,free,split,effects

LABELS=('U','N','S','O','P_F','L','F','R')
ORDER='LFR'
ZERO=np.zeros(2)


def solve(A,K):
    t=free(A,K)
    return t if np.linalg.norm(t)>1.e-14 else ZERO.copy()


def quadratic(t,k):
    return np.einsum('i,ij,j',t,k,t)


def lower(t,A,K):
    return np.einsum('ij,j->i',A,t).min()-quadratic(t,K)


def group_stats(z,dates,rho):
    mu=z.mean(0)
    x=z-mu
    assert (np.diff(dates[:,:23],axis=1)<np.timedelta64(0,'D')).all()
    assert (dates[:,0]<dates[:,23]).all()
    keys,idx=np.unique(dates,return_inverse=True)
    idx=idx.reshape(dates.shape)
    A=reductions(x*(1-rho[:,None]),idx)
    K=np.einsum('ij,ik->jk',x,x)+22*W
    return dict(x=x,mu=mu,rho=rho,A=A,K=K,idx=idx,keys=keys)


def center(group):
    if len(group)<9:
        return ZERO.copy(),ZERO.copy()
    days=np.unique(np.concatenate([g['keys'] for g in group]))
    rows=np.zeros((len(days)+1,2))
    K=np.zeros((2,2))
    for g in group:
        ix=days.searchsorted(g['keys'])+1
        rows+=g['A'][0]
        rows[ix]+=g['A'][1:]-g['A'][0]
        K+=g['K']
    K/=len(group)
    rows/=len(group)
    return solve(rows,K),solve(rows[:1],K)


def blend(A,K,U,L):
    q=lower(L,A,K)
    if q<=1.e-12:
        return U,0.
    alpha=q/(q+max(0.,lower(U,A,K)))
    return (1-alpha)*U+alpha*L,alpha


def personal(item,S,O,P):
    A=item['A']
    K=item['K']
    def shrink(t):
        return solve(A+44*np.einsum('ij,j->i',W,t),K+22*W)
    U=solve(A,K)
    L=shrink(O)
    R,alpha=blend(A,K,U,L)
    ts=dict(U=U,N=shrink(ZERO),S=S,O=O,P_F=P,L=L,F=shrink(P),R=R)
    if not alpha:
        np.testing.assert_array_equal(R,U)
    info={}
    for k,t in ts.items():
        b=np.einsum('ij,j->i',item['x'],t)
        gain=np.log1p(b)-item['rho']*b
        minimum=reductions(gain,item['idx']).min()
        q=lower(t,A,K)
        budget=quadratic(t,W)
        assert np.isfinite(t).all() and budget<=.25+1.e-12
        assert minimum>=q+22*budget-1.e-10*max(1.,abs(minimum))
        if k in ('R','U'):
            assert q>=-1.e-10
        info[k]=dict(t1=t[0],t2=t[1],Q=q,minimum=minimum,budget=budget,alpha=alpha)
    return ts,info


def apply(state,data,xp,names):
    z=transform(data)
    stakes={k:np.zeros_like(xp) for k in LABELS}
    params=[]
    pool={}
    n=np.zeros(len(names),dtype=int)
    if state is not None:
        i,train,dates,rho=state
        for j in range(len(names)):
            use=i==j
            n[j]=use.sum()
            if n[j]>=22:
                pool[j]=group_stats(train[use],dates[use],rho[use])
    S,_=center(list(pool.values()))
    for j,name in enumerate(names):
        donors=[a for k,a in pool.items() if k!=j]
        if j in pool:
            O,P=center(donors)
            ts,info=personal(pool[j],S,O,P)
            held=np.where(data[:,j,:1]>0,z[:,j]-pool[j]['mu'],0.)
            for k,t in ts.items():
                stakes[k][:,j]=np.einsum('ij,j->i',held,t)
        else:
            info={k:dict(t1=0.,t2=0.,Q=0.,minimum=0.,budget=0.,alpha=0.) for k in LABELS}
        for k in LABELS:
            params.append(dict(ticker=name,rule=k,n=n[j],others=len(donors),**info[k]))
    assert max(abs(x).max() for x in stakes.values())<=.5+1.e-12
    return {k:xp/(1.+v) for k,v in stakes.items()},stakes,params

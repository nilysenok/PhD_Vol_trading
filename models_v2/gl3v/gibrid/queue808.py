"""K811. Live adjacent steps only; triplets and matched phases never bridge gaps."""
import numpy as np
from . import queue807 as full
from .queue807 import NA,BAD,nearest,measure,marginals,SCALE,EPS


def keys(row):
    x=[int(r)**2 for r in row if r!=NA]
    q=sum(x)
    a=np.array(x,dtype=object)*SCALE**2
    return np.array([[nearest(u*len(x),50*q),nearest(u,q)] for u in a],dtype='<i8')


def personal(d,x,s):
    if (np.diff(d)<=np.timedelta64(0,'D')).any():
        raise ValueError('unordered axis')
    x=x.copy()
    x[d==BAD]=NA
    k=(x!=NA).sum(1)
    pos=np.flatnonzero(((x!=0)&(x!=NA)).any(1))
    out=np.zeros((len(s),55),dtype='<i8')
    j=d.searchsorted(s)-1
    out[:,0]=-1
    out[:,5:]=NA
    ready=j>=0
    out[ready,0]=d[j[ready]].astype('i8')
    out[ready,5:]=x[j[ready]]
    out[ready,2]=k[j[ready]]
    out[out[:,2]>0,1]=1
    count=pos.searchsorted(j)
    good=np.isin(j,pos)
    out[good,1]=2
    use=good&(count>=22)
    if use.any():
        assert (d[j[use]]<s[use]).all()
        bank=[keys(x[a]) for a in pos]
        for i in np.flatnonzero(use):
            z=count[i]
            assert pos[z-1]<j[i]
            w=np.concatenate(bank[z-22:z])
            ix=(9*len(w)-1)//10
            out[i,3:5]=np.partition(w,ix,axis=0)[ix]
        out[use,1]=3
    return out


def reversal(p,N,P,T,t,ok):
    parts=p.shape[:2]+(5,10)
    valid=ok.reshape(parts)
    e=np.zeros(parts,bool)
    e[...,1:-1]=valid[...,:-2]&valid[...,1:-1]&valid[...,2:]
    w=p*e.reshape(p.shape)
    Z=w.sum(-1)
    te=np.divide((w*T).sum(-1),Z,out=np.zeros_like(Z),where=Z>0)
    signs=P.astype(int)
    r=w*N*(np.roll(signs,-1,axis=-1)-np.roll(signs,1,axis=-1))
    return Z,(r*(T-te[...,None])).sum(-1),(r*(T-t[...,None])).sum(-1)


def phase(b,w,p,ok,dates):
    same=dates[:,:,None]==dates[:,None,:]
    same &= ~np.eye(dates.shape[1],dtype=bool)
    S,D,YS=np.zeros((3,)+dates.shape)
    common=np.zeros(dates.shape,bool)
    for k in range(0,50,10):
        span=slice(k,k+10)
        keep=ok[...,span]
        peers=same&keep.all(-1)[:,None,:]
        n=peers.sum(-1)
        valid=(n>=9)&(keep.sum(-1)>=2)
        common |= valid
        v=np.einsum('tij,tjk->tik',peers,b[...,span])/np.maximum(n[...,None],1)
        for i,j in zip(*np.where(valid)):
            at=keep[i,j]
            h=v[i,j,at]
            c=h-h.mean()
            weight=w[i,j,span][at]
            S[i,j]+=np.sum(c*weight)
            D[i,j]+=np.sum(np.roll(c,1)*weight)
            YS[i,j]+=p[i,j,span][at].sum()
    return common,S,D,YS


def signals(u):
    r=u[:,:,5:]
    live=u[:,:,1]==3
    ok=(r!=NA)&live[...,None]
    x=np.where(ok,r,0).astype(float)**2
    q=x.sum(2,keepdims=True)
    p=np.divide(x,q,out=np.zeros_like(x),where=q>0)
    T,T0=np.zeros((2,)+r.shape,bool)
    for i,j in zip(*np.where(live)):
        E,O=(keys(r[i,j])>u[i,j,3:5]).T
        T[i,j,ok[i,j]]=E
        T0[i,j,ok[i,j]]=O
    N=ok&(r<0)
    n,t,a,A=marginals(p,N,T)
    A0=marginals(p,N,T0)[3]
    interior=(np.minimum(n,t)-a>EPS)&(a-np.maximum(n+t-1,0)>EPS)
    Z,R,R0=reversal(p,N,r>0,T,t,ok)
    common,S,D,YS=phase(N*(T-t[...,None]),p*N*T,p,ok,u[:,:,0])
    assert np.min([Z,YS])>=0 and np.max([Z,YS])<=1+EPS
    return dict(common=common,interior=interior,tail=(T!=T0).any(2),n=n,t=t,a=a,
                A=A,A0=A0,R=R,R0=R0,S=S,D=D,Z=Z,YS=YS)


def summarize(u,stats):
    x=u[:,1]
    result=dict(days=len(x),missing=sum(x==0),flat=sum(x==1),cold=sum(x==2),
                live=sum(x==3),common=sum(stats['common']),interior=sum(stats['interior']))
    for k in 'ARS':
        result[k.lower()+'p']=sum(stats[k]>EPS)
        result[k.lower()+'n']=sum(stats[k]<-EPS)
    delta=abs(stats['S']-stats['D'])
    result.update(changed=sum(delta>EPS),triple=sum(stats['Z']>0),tail=sum(stats['tail']),
                  diffA=sum(abs(stats['A']-stats['A0'])>EPS),
                  diffR=sum(abs(stats['R']-stats['R0'])>EPS))
    result.update({k:stats[k].sum() for k in 'n t a A A0 R R0 S D Z YS'.split()})
    result.update({'abs'+k:abs(stats[k]).sum() for k in 'ARS'})
    result.update(absDiff=delta.sum())
    counts=[result['live']>=22 and result['interior']>0,result['live']>=22 and result['triple']>=22,
            result['common']>=22 and result['changed']>0]
    return result,np.array([b and result[k+'p']>0 and result[k+'n']>0
                            for b,k in zip(counts,'ars')],int)

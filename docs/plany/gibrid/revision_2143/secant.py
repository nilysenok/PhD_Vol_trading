"""Finite attribution by secants. No intermediate fits or hypothetical forecasts."""
import sys
import numpy as np
import pandas as pd
from scipy.linalg import block_diag,cho_factor,cho_solve
from .contrast import SOURCE,HERE,put,signed
from . import issue,laws,verify_transfer
from ..fundamental_2133 import inputs,joint,extend,verify_fit
from ..waves_1634 import bank


def exp_ratio(d):
    return np.divide(-np.expm1(-d),d,out=np.ones_like(d),where=d!=0)


def penalty():
    b,_=verify_fit._penalty(47,4)
    t=np.zeros((b.shape[1],b.shape[1]))
    for i,v in enumerate(b):
        idx=np.arange(len(v)-i)
        t[idx+i,idx]=t[idx,idx+i]=v[idx]
    return t


def split(w0,w1,valid,v):
    task=valid*(w1.sum((0,1))/(17*valid.sum(0)))
    name=valid*(w1.sum(0)/valid.sum(0))
    date=w1-name
    np.testing.assert_allclose((name-task).sum((0,1)),0.,atol=1.e-9)
    np.testing.assert_allclose(date.sum(0),0.,atol=1.e-9)
    assert np.max(abs(task-w0+name-task+date-(w1-w0)))<1.e-12
    stages={'task':task-w0,'name':name-task,'date':date}
    quarter=v.astype('datetime64[M]').astype(int)//3
    for j in np.unique(quarter[valid]):
        label=str(1970+j//4)+'Q'+str(1+j%4)
        stages[label]=date*(quarter==j)
    stages['peak']=date*(v==np.datetime64('2014-12-16'))
    return {k:d.reshape(-1,22) for k,d in stages.items()}


def decompose(key,db,data,archive):
    train=inputs.training(data,key,0)
    b,x,y,v=train
    w0=joint.weights(y,v,4)
    w1=laws.weights(y,v,2145)
    np.testing.assert_allclose(w1,verify_transfer.weights(y,v,2145),rtol=1.e-13,atol=1.e-14)
    parts=split(w0,w1,y>0,v)
    w0,w1=[w.reshape(-1,22) for w in (w0,w1)]
    a=np.where(y>0,y/b[...,None],0.).reshape(-1,22)
    tilde=extend.extend(b,x,1,0).reshape(-1,47)
    base,test=data[key][0][:2]
    grid=extend.extend(base,test,1,0)
    betas=[]
    for folder,num in ((SOURCE/'result',2142),(issue.OUT,2145)):
        for f in ('parameters.npz','LOCK.json'):
            assert bank.ref.digest(folder/f)==bank.read(folder/'RECEIPT.json')['outputs'][f]
        lock=bank.read(folder/'LOCK.json')
        with np.load(folder/'parameters.npz',allow_pickle=False) as reg:
            beta=reg[key+'_'+str(num)]
            betas.append(beta)
            p=base[...,None]*np.exp(np.einsum('tij,hj->tih',grid,beta))
            for h in laws.H:
                k=key+'_'+str(h)
                assert issue.digest(db[k]['y'])==lock[k]['labels']
                assert issue.digest(p[:,:,h-1])==lock[k]['forecasts'][str(num)]
    z0,z1=[np.dot(tilde,beta.T) for beta in betas]
    r0=a*np.exp(-z0)
    s0,s1=1.-r0,1.-a*np.exp(-z1)
    D=r0*exp_ratio(z1-z0)
    dbeta=betas[1]-betas[0]
    for t in (0.,.5,1.):
        w=(1.-t)*w0+t*w1
        s=t*s0+(1.-t)*s1
        np.testing.assert_allclose(w1*s1-w0*s0,w*D*(z1-z0)+s*(w1-w0),atol=1.e-11,rtol=1.e-11)
        rhs=-np.dot((s*(w1-w0)).T,tilde)
        inv=joint.solve(*joint.operator(47,4),tilde,w*D,rhs)
        np.testing.assert_allclose(dbeta,inv,rtol=1.e-9,atol=1.e-10)
        hess=penalty()+block_diag(*[np.dot(tilde.T,tilde*u[:,None]) for u in (w*D).T])
        factor=cho_factor(hess)
        assert np.max(abs(cho_solve(factor,rhs.ravel())-inv.ravel()))<1.e-10
        for h in laws.H:
            k=key+'_'+str(h)
            obs=db[k]['y']
            ok=obs>0
            wt=ok/(17*ok.sum(0))
            ell0,ell1=[np.einsum('tij,j->ti',grid,beta[h-1]) for beta in betas]
            ratio=np.where(ok,obs/base,0.)*np.exp(-ell0)
            ext=wt*(1.-ratio*exp_ratio(ell1-ell0))
            g=np.zeros_like(dbeta)
            g[h-1]=np.einsum('ti,tij->j',ext,grid)
            change=archive.loc[(2145,key[-4:],h)]-archive.loc[(2142,key[-4:],h)]
            assert abs((g*dbeta).sum()-change)<1.e-11
            adjoint=cho_solve(factor,g.ravel()).reshape(22,47)
            coeff=-s*np.dot(tilde,adjoint.T)
            d={label:(coeff*u).sum() for label,u in parts.items()}
            assert abs(d['task']+d['name']+d['date']-change)<1.e-10
            assert abs(sum(v for i,v in d.items() if 'Q' in i)-d['date'])<1.e-11
            for label,val in d.items():
                yield dict(year=key[-4:],h=h,t=t,delta=change,part=label,value=val)


def main(write):
    for name in ('SECANT.md','secant.py'):
        bank.ref.frozen(HERE/name)
    issue.intent()
    db,data=inputs.build()
    archive=pd.concat([signed(root) for root in (SOURCE/'result',issue.OUT)])
    loss=archive.set_index(['round','block','h']).loss.sort_index()
    out=pd.DataFrame([row for key in ('full_2016','T2019_2018') for row in decompose(key,db,data,loss)])
    put('secant',out,write)
    print(out[out.part.isin(['name','task','date','2014Q4','peak'])].groupby(
        ['year','t','part']).value.mean().unstack().round(7))
    print('PASS 2145–2142 exact signed differences')


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    main(bool(sys.argv[1:]))

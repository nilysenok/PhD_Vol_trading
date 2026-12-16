"""Independent K838 path kernels and ESS-matched compressed control."""
import numpy as np
from scipy.optimize import brentq


def project(a):
    out=np.array(a,copy=True)
    out[..., :17]=np.mean(a[..., :17],axis=-1,keepdims=True)
    out[..., 17:21]=np.mean(a[..., 17:21],axis=-1,keepdims=True)
    return out


def sorted_path(a):
    return np.concatenate([np.sort(a[..., :17],axis=-1),np.sort(a[...,17:21],axis=-1),a[...,21:]],axis=-1)


def ess(w):
    return float(np.sum(w)**2/np.sum(w*w)) if np.any(w) else 0.


def query(a,z,train_a,train_z,ratio,dates,b,l_j):
    assert len(np.unique(dates))==len(dates)
    gap=np.sum((train_z-z)**2,axis=1)/3
    distances={
        'C':np.sum((project(train_a)-project(a))**2,axis=1)+gap,
        'F':np.sum((train_a-a)**2,axis=1)+gap,
        'S':np.sum((sorted_path(train_a)-sorted_path(a))**2,axis=1)+gap}
    assert np.min(distances['F']-distances['C'],initial=0)>-1e-10
    weights={k:np.exp(-d/2) for k,d in distances.items()}
    d=distances['C'];offset=d-d.min();target=ess(weights['F'])
    minimum=int(np.sum(offset<=1e-12));maximum=len(offset)
    matched=minimum-1e-8<=target<=maximum+1e-8
    temperature=0.
    if matched:
        if abs(target-maximum)<=1e-8:
            temperature=0.;wm=np.ones_like(d)
        else:
            high=1.
            for _ in range(41):
                if ess(np.exp(-high*offset))<=target:break
                high*=2
            if high>2**40 or ess(np.exp(-high*offset))>target+1e-8:
                matched=False;temperature=min(high,float(2**40))
            else:
                temperature=brentq(lambda t:ess(np.exp(-t*offset))-target,0,high,xtol=1e-13)
                wm=np.exp(-temperature*offset)
        if matched:
            wm*=np.sum(weights['F'])/np.sum(wm)
            weights['M']=wm
            assert abs(ess(wm)-target)<=1e-8
            np.testing.assert_allclose(np.sum(wm),np.sum(weights['F']),atol=1e-12,rtol=1e-12)
    forecasts={}
    for k,w in weights.items():
        mu=(22+np.sum(w*ratio))/(22+np.sum(w))
        forecasts[k]=l_j*np.exp(np.clip(np.log(mu),-.5,.5))
    return forecasts,weights,temperature,matched


def synthetic():
    rng=np.random.default_rng(42)
    paths=rng.uniform(.1,2,(60,22));paths=np.sqrt(22)*paths/paths.sum(axis=1,keepdims=True)
    a=paths[0];z=rng.uniform(-1,1,3);zz=rng.uniform(-1,1,(60,3));r=rng.uniform(.2,2,60)
    result,w,t,match=query(a,z,paths,zz,r,np.arange(60),1.,1.)
    assert match and set(result)==set('CFSM')
    p=project(paths);res=paths-p
    np.testing.assert_allclose(np.sum((paths-a)**2,axis=1),
        np.sum((p-project(a))**2,axis=1)+np.sum((res-(a-project(a)))**2,axis=1),atol=1e-12)
    perm=np.r_[np.arange(16,-1,-1),np.arange(20,16,-1),21]
    second,w2,_,_=query(a[perm],z,paths[:,perm],zz,r,np.arange(60),1.,1.)
    for k in result:np.testing.assert_allclose(result[k],second[k],atol=1e-12)
    zero,*_=query(a,z,paths,zz,np.ones(60),np.arange(60),1.,1.)
    assert all(v==1 for v in zero.values())
    changed_b,*_=query(a,z,paths,zz,r,np.arange(60),10.,1.)
    for k in result:np.testing.assert_allclose(result[k],changed_b[k],atol=1e-14)
    neutral,*_=query(a,z,paths,zz,np.ones(60),np.arange(60),100.,2.)
    assert all(v==2 for v in neutral.values())
    print('independent831 synthetic PASS')


if __name__=='__main__':synthetic()

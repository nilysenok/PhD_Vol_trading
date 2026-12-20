"""Invented panel, no external inputs. Exact level and differentiated checks."""
from time import perf_counter
import numpy as np
from . import physical as p, verify as v, verify_fit as u
from models_v2.gl3v.gibrid.dynamic_joint_a import synthetic,objective,filter as gf,arrival


def fake():
    rng=np.random.default_rng(1134)
    t,c=synthetic.fixture(17)
    t[69:]*=.2
    t[34:52]=np.linspace(-1.6,1.9,18)
    t[41]=0
    c-=8
    pi=np.broadcast_to([.95,.94,.93,.91,.94,.02,0.],(17,7)).copy()
    pi[:,2]=np.linspace(.63,.9,17)
    rv=rng.lognormal(c,.65,(700,17))
    rv[rng.random(rv.shape)<.08]=0
    rv[np.arange(700)%7>4]=0
    dates=np.flatnonzero(rv.any(1))[20:]
    y=rng.lognormal(c[None,:,None],.5,(len(dates),17,3))
    y[rng.random(y.shape)<.1]=0
    return t,c,pi,rv,0,dates,y


def match(a,b,tol=1e-10):
    np.testing.assert_allclose(a,b,rtol=tol,atol=tol*1e-5)


def check():
    t,c,pi,rv,s,dates,y=fake()
    start=perf_counter()
    f,z=p.tangent(t,c,pi,rv,s,dates)
    print('Analytic sensitivity',round(perf_counter()-start,3),'s')
    complex_f=v.predict(t+1e-20j*p.axes(t),c,pi,rv,s,dates)
    dz=complex_f.imag.transpose(1,2,3,0)/(1e-20*f[...,None])
    match(f,complex_f[0].real)
    print('Maximum absolute sensitivity error',abs(dz-z).max())
    np.testing.assert_allclose(z,dz,atol=1e-10,rtol=0.)
    init=[]
    for model in (p,u):
        start=perf_counter()
        init.append(model.fit(t,c,pi,rv,s,dates,y))
        print(model.__name__,'fit',round(perf_counter()-start,3),'s')
    for a,b in zip(*init):
        np.testing.assert_allclose(a,b,atol=1e-10,rtol=0.)
    new,coeff=init[0]
    assert (np.linalg.norm(coeff,axis=1)<=1+1e-12).all()
    for pos in [0,len(dates)//2,-1]:
        k=int(dates[pos])
        history=[(j,[(int(i),'POSITIVE',rv[j,i]) for i in np.flatnonzero(rv[j]>0)]) for j in range(k)]
        point=objective.evaluate(t,c,history,1.)
        params=point['parameters']
        ref=arrival.integrate(params,*gf.posterior(params,point['state']),k-1,k,pi,1e-13,1e-13,10000)
        match(f[pos],ref['forecasts'])
    out=[]
    for model in (p,v):
        start=perf_counter()
        a=model.predict(new,c,pi,rv,s,dates)
        out.append(a)
        print(model.__name__,'forecast',round(perf_counter()-start,3),'s')
        m=len(dates)//2
        k=dates[m-1]
        poison=rv.copy()
        poison[k:]*=41
        for obs in [rv[:k],poison]:
            match(a[:,:m],model.predict(new,c,pi,obs,s,dates[:m]))
        with np.testing.assert_raises(ValueError):
            model.predict(new,c,pi*.01,rv,s,dates)
    match(*out)
    hist=[(a[:,:100,:,0],f[:100,:,0],f[:100,:,0]*1.3,f[:100,:,0],y[:100,:,0])]
    args=(a[:,100:,:,0],f[100:,:,0],f[100:,:,0]*1.03,f[100:,:,0]*.97)
    for h in [[],hist]:
        one,two=p.combine(*args,h),u.combine(*args,h)
        match(one,two)
        assert one.shape==(50,len(dates)-100,17)
        if not h:
            np.testing.assert_array_equal(one[30:],np.broadcast_to(args[2],one[30:].shape))
    print('PASS 17 × 3, 10 paths, 50 procedures, future perturbations')


if __name__=='__main__':
    check()

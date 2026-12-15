import numpy as np
import pytest
from scipy.linalg import block_diag
from models_v2.gl3v.gibrid import queue796 as r,queue795 as ranks


def sample():
    g=np.random.default_rng(796)
    x=g.uniform(-1,1,(4,33,5))
    x-=x.mean(1,keepdims=True)
    return x,g.lognormal(size=(4,33))


def test_gradient_and_schur():
    x,y=sample()
    b=x[:,0]/5
    for mode in r.PEN:
        g,h,_=r.residual(x,y,b,mode)
        lam,c=r.penalty(4,mode)
        big=block_diag(*h)-c*np.tile(np.eye(5),(4,4))
        direct=np.linalg.solve(big,g.flatten())
        np.testing.assert_allclose(direct,r.step(h,g,c).flatten(),atol=1.e-13)
        def obj(beta):
            z=r.predict(x,beta)
            return (y*np.exp(-z)+z).sum()+.5*(lam*(beta**2).sum()-c*(beta.sum(0)**2).sum())
        a=x[:,1]*1.e-6
        np.testing.assert_allclose(obj(b+a)-obj(b-a),2*(g*a).sum(),atol=1.e-12)
        np.testing.assert_allclose(r.residual(x,y,b+a,mode)[0]-r.residual(x,y,b-a,mode)[0],
            2*np.einsum('ij,j->i',big,a.ravel()).reshape(b.shape),atol=1.e-12)
        if mode=='J':
            np.testing.assert_allclose(np.diag(big),np.diag(block_diag(*r.residual(x,y,b,'Dg')[1])))


def test_identical_and_outlier():
    x,y=sample()
    y[0,0]=5000
    x[:,:,3]=x[:,:,0]
    x[:,:,4]=0
    for mode in r.PEN:
        beta,e=r.solve(x,y,mode)
        assert e<=1.e-11 and not beta[:,4].any()
        np.testing.assert_allclose(beta,r.solve(x[::-1],y[::-1],mode)[0][::-1],atol=1.e-12)
        np.testing.assert_allclose(beta[:,3],beta[:,0],atol=1.e-12)
    x[1:]=x[0]
    y[1:]=y[0]
    np.testing.assert_allclose(r.solve(x,y,'J')[0],r.solve(x,y,'L')[0],atol=1.e-12)


def test_masks_and_maturity():
    start=np.datetime64('2015-03-01')
    g=np.random.default_rng(796)
    s=np.repeat(start+np.arange(24),17)
    j=np.tile(np.arange(17),24)
    z=g.normal(size=(len(s),10))
    rho=g.lognormal(size=len(s))
    cut=start+26
    with pytest.raises(ValueError):
        r.eligible([(s,s+3,j,z,rho)],cut)
    k=(j!=0)|(s<start+21)
    a,rows,ready=r.eligible([(s[k],s[k]+1,j[k],z[k],rho[k])],cut)
    assert a['active_names']==16 and rows[0]==21
    ok=np.ones((2,17),bool)
    ok[1,2]=False
    xp=np.ones_like(ok,float)
    pred,_,_=r.apply(ready,rows,z[:34].reshape(2,17,10),ok,xp,list(range(17)))
    for f in pred.values():
        assert (f[:,0]==1).all() and f[1,2]==1
    assert r.eligible([],cut)[2] is None
    assert r.eligible([(s,s+1,j,z*0,rho)],cut)[2] is None


def test_physical_cut():
    d=np.arange('2015-01-01','2015-05-01',dtype='datetime64[D]')
    rv=np.random.default_rng(796).random((len(d),17))
    s=d[23:71]
    def run(days,values):
        k=days.searchsorted(s[:-2])
        z,ok=r.transform(ranks.query(days,values,s)[0])
        t,i=np.where(ok[:-2])
        _,rows,state=r.eligible([(s[t],days[k[t]+1],i,z[t,i],values[k[t]+1,i])],s[-1])
        return r.apply(state,rows,z[-1:],ok[-1:],np.ones((1,17)),range(17))[0]
    a=run(d,rv)
    rv[70:]=1.e3
    for b in (run(d,rv),run(d[:70],rv[:70])):
        for key in a:
            np.testing.assert_array_equal(a[key],b[key])

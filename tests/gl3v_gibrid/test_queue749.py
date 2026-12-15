import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue749 as r


def sample():
    gen=np.random.default_rng(42)
    x=gen.uniform(-1,1,(50,17))
    z,w,_=r.c.state(x)
    a=r.features(x,z[0],w[0])
    return a,gen.exponential(size=x.shape)


def test_matching():
    a,y=sample()
    for theta in [np.ones(16)*10,np.zeros(16),np.arange(16)/100]:
        f=a[:,:,34:]
        beta,n,b=r.balanced(f,theta)
        np.testing.assert_allclose(b.sum(2),0.,atol=1.e-14)
        assert abs(b).max()<=.5
        np.testing.assert_allclose(b[:2],-b[2:])
        assert np.allclose((b[0]**2).sum(1),(b[1]**2).sum(1))
        if not theta.any():
            assert n['zero']==50
        u=np.linalg.qr(np.random.default_rng(55).normal(size=(16,16)))[0]
        other=r.balanced(np.einsum('tij,jk->tik',f,u),np.einsum('ij,i->j',u,theta),
                         np.einsum('ij,jk->ik',r.c.Q,u))[2]
        np.testing.assert_allclose(other,b,atol=1.e-14)


def test_history():
    a,y=sample()
    def run(a,y):
        day=np.repeat(np.arange(40),17)
        old=[(day,day+1,np.tile(np.arange(17),40),[a[:40].reshape(-1,50)],y[:40].ravel())]
        with pytest.raises(ValueError):
            r.prepare(old,40,0)
        t=r.prepare(old,41,0)
        assert t[1]
        return r.issue(a[40:41],old,True,t)[2]
    base=run(a,y)
    y[40:]=1.e9
    a[41:]=0
    np.testing.assert_array_equal(run(a,y),base)
    np.testing.assert_array_equal(run(a[:41],y[:40]),base)


def test_degenerate():
    a,y=sample()
    mat=a.reshape(-1,50).copy()
    mat[:,34:]=mat[:,:16]
    assert r.orthogonal(mat,np.ones(len(mat)))[2]['sigma2']<1.e-16
    assert not r.prepare([],0,0)[1]


def test_prices():
    a,y=sample()
    y[1:5,2:7]=np.nan
    xp=np.ones_like(y)
    steps=r.balanced(a[:,:,34:],np.arange(16))[2]
    ans=dict(zip(['MI','MS','MO','MN'],steps))
    row=list(r.effects(y,xp,xp,ans))[0]
    def loss(b):
        v=y*(1+b)
        return np.nanmean(v-np.log(v)-1,axis=0).mean()
    assert abs(loss(steps[1])-loss(steps[0])-row['dlinear']+row['dcost'])<1.e-14

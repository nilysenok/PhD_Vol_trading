import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue805 as r


def build(n=60):
    i=np.tile(np.arange(17),n)
    v=np.repeat(np.arange(n),17)
    z=.5+np.sin(i+v)**2+i/30
    return (v-1,v,i,z)


def test_centres():
    s,v,i,z=build()
    for j in range(17):
        x=z[i==j]
        res,_=r.queue804.decompose(x)
        np.testing.assert_allclose(r.parts(x),[res[k] for k in ('H','minus','plus')])
    assert np.isclose(r.parts(z)[1:].sum(),np.mean(z)-r.parts(z)[0])
    a=np.repeat([.5,2.],10)
    assert r.parts(a)[1:].sum()>0
    np.testing.assert_allclose(r.parts(a[:10])[1:],0,atol=1.e-14)
    np.testing.assert_allclose(r.parts(a[10:])[1:],0,atol=1.e-14)


def test_names():
    s,v,i,z=build()
    a=r.ratios([(s,v,i,z)],60,np.ones(17,bool))
    np.testing.assert_allclose(a[:,:3].sum(1)-2*a[:,-1],a[:,4])
    z[i==0]*=10.
    b=r.ratios([(s,v,i,z)],60,np.ones(17,bool))
    np.testing.assert_allclose((b[0,4]-a[0,4]),60/82*(b[0,5]-a[0,5]))
    assert a[1,4]!=b[1,4]
    common=r.ratios([(s,v,i,np.ones_like(z))],60,np.ones(17,bool))
    np.testing.assert_allclose(common,1.)
    np.testing.assert_array_equal(r.ratios([],1,np.zeros(17,bool)),np.ones((17,6)))


def test_maturity():
    a=build(100)
    enabled=np.ones(17,bool)
    def compute():
        return r.ratios([tuple(t[a[1]<60] for t in a)],60,enabled)
    u=compute()
    a[-1][a[1]>=60]=100.
    np.testing.assert_array_equal(compute(),u)
    np.testing.assert_array_equal(u,r.ratios([build()],60,enabled))
    with pytest.raises(ValueError):
        r.ratios([a],60,enabled)

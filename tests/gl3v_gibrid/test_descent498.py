import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug498_500 import weights,state,learn,coefficients,LIMIT


def test_fit():
    w = weights([1,1,1,2])
    np.testing.assert_array_equal(w,[2/3,2/3,2/3,2])
    x = np.array([[1.,0.,1.],[1,1,0],[0,2,1],[0,0,1]])
    y,u,cash = np.array([3.,1.,7.,50.]),np.ones(4),np.arange(4.)
    a = np.array([.1,.2,-.1])
    def obj(b):
        f = u*np.exp((x@b).clip(-LIMIT,LIMIT))+cash
        assert np.all(f>cash)
        z = y/f
        return w@(z-np.log(z)-1)+2.5*((b-a)**2).sum()
    g = state(x,y,u,cash,w,a,a,5)[3]
    for v in np.eye(3)*1.e-5:
        np.testing.assert_allclose(g@v,(obj(a+v)-obj(a-v))/2,rtol=1.e-8)
    values = [obj(learn(x,y,u,cash,w,a,5,i)) for i in range(7)]
    assert values[0]>values[1] and np.all(np.diff(values)<=0)


@pytest.mark.parametrize('n',[498,499,500])
def test_cut(n):
    t = pd.to_datetime(['2018-03-30','2018-03-31','2018-04-04','2018-06-30'])
    p = pd.DataFrame(dict(date=t,tp=t+pd.Timedelta(days=1),rv=[2.,9.,8.,1.],
                          C=1.,M=1.,w=.5,L=1.,f_harj=1.,D=.2,ticker='A'))
    x = np.ones((4,3))*.4
    b = coefficients(p,x,n)[22]
    assert not b[:2].any() and b[2].any()
    np.testing.assert_array_equal(b[2],b[3])
    p.loc[1:,'rv'] = 99999
    np.testing.assert_array_equal(b,coefficients(p,x,n)[22])


def test_matmul_guard(monkeypatch):
    from models_v2.gl3v.gibrid.krug498_500 import product
    with pytest.raises(FloatingPointError):
        product(np.array([np.inf]),np.ones(1))
    monkeypatch.setattr(np,'einsum',lambda *args,**kwargs:np.array(2.))
    with pytest.raises(FloatingPointError):
        product(np.ones(1),np.ones(1))


def test_displacement():
    from models_v2.gl3v.gibrid.krug498_500 import displacement
    t = np.array([.5,2.,-2.,0.,-2.])
    d = np.array([1.e-18,.5,2.,1.,4.])
    np.testing.assert_array_equal(displacement(t,d),[1.e-18,0.,LIMIT,LIMIT,2*LIMIT])

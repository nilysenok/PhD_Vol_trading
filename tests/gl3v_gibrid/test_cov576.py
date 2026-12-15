import numpy as np
import pytest
from models_v2.gl3v.gibrid import krug576_578 as m
from models_v2.gl3v.gibrid.tail574 import contrast


def test_pure_interaction():
    x = np.arange(100)//50
    y = 1.+np.arange(100)%2
    w = np.where(x==1,y,3.-y)
    p = m.decompose(y,1./w,x)
    np.testing.assert_array_equal(p[5:9],[0.,0.,.5,.5])
    assert m.effect(p,0)[-1]==m.effect(p,1)[-1]==0.
    assert m.effect(p,2)[-1]>0.


def test_constant():
    x = np.arange(91)%2
    y = 1.+np.arange(91)
    one = np.ones(91)*.123456
    d = m.decompose(one,y,x)
    assert d[5]==d[7]==0.
    a = m.decompose(y,one,x)
    assert a[6]==a[7]==0.
    z = m.decompose(y,y,0*x)
    assert not z[5:10].any()
    assert m.effect(z,0)[-1]==0.
    for i in [0,1,2,3,None]:
        np.testing.assert_array_equal(m.effect(m.decompose(0*y,y,x),i)[14:16],[1.,1.])


def test_offsetting_channels():
    x = np.arange(400)%2
    r = np.where(x==1,1000.,1.)
    p = m.decompose(r,r,x)
    assert p[8]==0.
    for i in [0,1]:
        a = m.effect(p,i)
        assert a[13]<1. and min(a[14:16])==pytest.approx(.5)
        assert a[14:16].mean()==pytest.approx(1.)


def test_identity():
    rng = np.random.default_rng(576)
    for n in [22,33,121,321]:
        x = rng.integers(0,2,size=n)
        y,f = np.exp(rng.normal(size=(2,n)))
        p = m.decompose(y,f,x)
        v = m.effect(p,3)
        np.testing.assert_allclose(v[14:16],contrast(y/f,x)[1],rtol=0.,atol=1.e-14)
        parts = sum(m.effect(p,i)[11:13] for i in range(3))
        np.testing.assert_allclose(parts,v[11:13],rtol=0.,atol=1.e-14)
        for i in range(3):
            a = m.effect(p,i)
            assert a[14+x].mean()==pytest.approx(p[4])
            np.testing.assert_allclose(a[14:16],m.effect(m.decompose(1.e5*y,1.e5*f,x),i)[14:16])


def test_truncated_inputs():
    from models_v2.gl3v.gibrid.krug564_566 import mem
    import pandas as pd
    g = pd.DataFrame(dict(date=pd.date_range('2015-01-02',periods=121),
                          B=1.,y=np.arange(121.),tri_joint=np.arange(121)%2,
                          h=22,ticker='x',drop_train=False))
    g['tp'] = g.date+pd.Timedelta(days=22)
    def fit(b):
        old = mem.mature((None,b),g.date.iloc[98])
        return m.profile(old,5,None,None,1.)
    expected = fit(g.iloc[:76])
    g.loc[76:,'y'] = 1.e9
    g.loc[98:,'tri_joint'] = 0.
    for key,(_,b,_,_) in fit(g).items():
        np.testing.assert_array_equal(b,expected[key][1])

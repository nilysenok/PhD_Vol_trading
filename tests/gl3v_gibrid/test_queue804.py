import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue804 as r


def test_shape():
    a,p=r.decompose(np.array([.5,1.5]))
    np.testing.assert_allclose([a['H'],a['minus']+a['plus']],[.875,.125])
    assert p[0]==0 and p[1]>0 and a['left_p']==0
    assert r.decompose(np.full(30,.37))[0]['eff_p']==0
    assert r.decompose(np.array([]))[0]['ok']==0
    assert r.mass(np.array([0.,5.,5.]))==(.5,2.,1.)
    z=np.exp(np.linspace(-4,4,91))
    row,_=r.decompose(z)
    np.testing.assert_allclose(np.mean((z-row['H'])**2/(1+z)),row['minus']+row['plus'])


def test_coincidences():
    dates=np.arange(24)
    a=np.linspace(1.,10.,24)
    b=a*a
    q=r.coincidence((dates,a),(dates,b))
    cross=[np.sum(a*np.roll(b,i))/(a.sum()*b.sum()) for i in dates]
    np.testing.assert_allclose(np.mean(cross),1/24)
    np.testing.assert_allclose(q['before'],cross[0]-np.mean(cross))
    assert q['after']>0
    assert r.coincidence((dates,a),(dates,np.eye(24)[1]))['ok']==0
    assert r.inversions([1.,2.,3.],[3.,1.,1.])==2
    assert r.inversions([1.,1.+1.e-14],[3.,0.])==0


def test_clock():
    d=np.arange(40)
    v=np.repeat(d,2)
    i=np.tile([0,1],40)
    s=v-i-1
    z=.5+v/40
    def past(a,trim=80):
        q=a[:trim]
        use=v[:trim]<30
        hist=[(s[:trim][use],v[:trim][use],i[:trim][use],q[use])]
        return dict.fromkeys('GBU',hist)
    first=r.measure(past(z),30,['a','b'])
    z[v>=30]*=10.
    assert first==r.measure(past(z),30,['a','b'])
    assert first==r.measure(past(z,60),30,['a','b'])
    with pytest.raises(ValueError):
        r.measure(past(z),29,['a','b'])
    assert first[1][0]['n']==30

import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue806 as r


def build(n=60):
    i=np.tile(np.arange(17),n)
    v=np.repeat(np.arange(n),17)
    z=.5+np.sin(i+v)**2+i/30
    return (v-1,v,i,z)


def calc(hist,cut=60):
    network,rows=r.network(hist,cut,list(range(17)),bool(hist))
    return r.ratios(*network),rows


def test_scale():
    x=np.array([.5,1.5])
    np.testing.assert_allclose(r.align(2*x,np.array([.875])),.5)
    np.testing.assert_allclose(r.centre(x*2),5/3)
    np.testing.assert_allclose(r.centre(np.full(2,1.e18)),1.e18)
    with pytest.raises(ValueError):
        r.align(np.array([0.,1.]),np.array([2.]))
    with pytest.raises(ValueError):
        r.align(x,np.array([-1.]))
    s,v,i,z=build()
    for y in (np.ones_like(z),.5+v%2):
        m,links=calc([(s,v,i,y*(1.+i))])
        np.testing.assert_allclose(m[:,[0,1,2,6,7]],np.repeat(m[:,3:4],5,axis=1))
        assert not np.allclose(m[:,4:6],m[:,3:4]) or np.ptp(y)==0
        assert all(t['ticker']!=t['donor'] for t in links)
        if np.ptp(y)==0:
            assert max(a['plus']+a['minus'] for a in links)<1.e-25


def test_dates():
    s,v,i,z=build()
    keep=(i!=1)|(v!=10)
    sample=tuple(x[keep] for x in (s,v,i,z))
    m,rows=calc([sample])
    assert rows[0]['common']==59
    at=(sample[2]==1)
    sample[-1][at]=np.roll(sample[-1][at],1)
    after,links=calc([sample])
    np.testing.assert_allclose(links[0]['match'],rows[0]['shift'])
    np.testing.assert_allclose(after[:,[0,1,3,4,5,6]],m[:,[0,1,3,4,5,6]])
    assert abs(m[0,2]-after[0,2])>1.e-9
    assert abs(m[0,7]-m[0,2])>1.e-9


def test_support():
    hist=build(100)
    def prefix():
        return calc([tuple(x[hist[1]<60] for x in hist)])
    a,net=prefix()
    hist[3][hist[1]>=60]=1000.
    np.testing.assert_array_equal(prefix()[0],a)
    b,rows=calc([build()])
    np.testing.assert_array_equal(b,a)
    assert rows==net
    with pytest.raises(ValueError):
        calc([hist])
    with pytest.raises(ValueError):
        calc([build(),build()])
    m,links=calc([])
    np.testing.assert_array_equal(m,np.ones((17,8)))
    assert not any(t['common'] for t in links)

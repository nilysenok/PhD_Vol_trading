import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pair591 as p, screen591 as r


def fixture():
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.date_range('2014-11-01',periods=115)
    rng = np.random.default_rng(591)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.1*rng.normal(size=17*len(d))),jump=0.))
    x.jump = .2*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.eq(d[45]))]
    return x,names,d.to_numpy('datetime64[D]')


@pytest.mark.parametrize('m',p.METHODS)
@pytest.mark.parametrize('extended',[False,True])
def test_derivatives(m,extended):
    rng = np.random.default_rng(591)
    y = rng.uniform(0.,2.,(29,17))
    y[0,2] = 0.
    z = rng.normal(size=y.shape)
    o = rng.uniform(size=y.shape)<.8
    fn = p.objective(y,o,z,m,extended)
    x = rng.normal(size=35 if extended else 17)*.2
    v = rng.normal(size=len(x))
    value,g,h = fn(x)
    eps = 1.e-5
    up,a,_ = fn(x+eps*v)
    down,b,_ = fn(x-eps*v)
    np.testing.assert_allclose((up-down)/(2*eps),np.sum(g*v),atol=2.e-8)
    np.testing.assert_allclose((a-b)/(2*eps),np.einsum('ij,j->i',h,v),atol=2.e-8)
    assert np.linalg.eigvalsh(h).min()>=22/17-1.e-12
    fit,norm = p.solve(y,o,z,m,extended)
    assert norm<=1.e-9 and fn(fit)[0]<=value
    for target,mask in [(np.ones_like(y),np.ones_like(o)),(y,np.zeros_like(o))]:
        np.testing.assert_array_equal(p.solve(target,mask,z,m,extended)[0],0.)


def test_one_pair():
    o = np.zeros((1,17),bool)
    o[0,:2] = True
    y = np.arange(17.).reshape(1,-1)
    fn = p.objective(y,o,y,'P',False)
    v,g,_ = fn(np.zeros(17))
    assert np.isclose(v,2*np.log(2.)/289)
    np.testing.assert_allclose(g[:2],[1/289,-1/289])


def test_window_break_and_zero():
    x,n,d = fixture()
    a = p.query(x,d[22:],n)
    assert np.isclose(a['B'][0,0],x.rv[:22].mean())
    assert np.isclose(a['C'][0,0],x.rv[:22].max()/x.rv[:22].sum())
    assert np.isclose(a['J'][0,0],.2)
    j = np.flatnonzero(d==np.datetime64('2015-01-20'))[0]
    assert (a['t'][j-22+1:j+1,0]==-1).all()
    assert a['t'][j+1,0]>=0
    x.loc[(x.ticker=='T00')&x.date.eq(pd.Timestamp(d[28])),'rv'] = 0
    y,o,tp = p.training(x,d[22:],n,1,d[-1],p.query(x,d[22:],n))
    assert y[5,1]==0. and o[5,1] and not o[7,1]
    assert not o[j-23,0] and not o[-2,1]


@pytest.mark.parametrize('h',[1,5,22])
def test_mask_and_future(h):
    x,n,d = fixture()
    s = d[84]
    axis = d[23:85]
    x2 = x.copy()
    x2.loc[x2.date>=pd.Timestamp(s),'rv'] = 1.e5
    expected = None
    for frame in (x,x2,x.loc[x.date<pd.Timestamp(s)]):
        a = p.query(frame,axis,n)
        result = r.study(a,axis,n,h,s,frame,{'support':[],'params':[]})
        if expected is not None:
            for name in p.RULES:
                np.testing.assert_array_equal(expected[name],result[name])
        expected = result
        y,o,tp = p.training(frame,axis,n,h,s,a)
        assert not o[22,2]
        assert tp[21,2]==d[44+h+1] and tp[21,0]==d[44+h]
        assert (tp[o]<s).all()
    with pytest.raises(ValueError):
        r.source('2019-12-31')


def test_norm():
    b = np.ones((3,17))
    f = np.tile(np.linspace(-.5,.4,17),(3,1))
    ok = np.ones_like(b,bool)
    ok[1,2:] = False
    ok[2,1:] = False
    raw,new = p.allocate(b,ok,f)
    assert raw[2,0]==1 and new[2,0]==1
    assert (new[1,2:]==1).all()
    np.testing.assert_allclose(new.sum(axis=1),17.)
    y = np.exp(f*.3)
    z = raw/new
    np.testing.assert_allclose(r.metrics(y,new)[0]-r.metrics(y,raw)[0],
                               (z-1)*y/raw-np.log(z),atol=1.e-14)

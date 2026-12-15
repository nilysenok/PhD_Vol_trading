from models_v2.gl3v.gibrid import path598 as f,screen598 as r
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pair591 as p, option597 as o


def fixture():
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.date_range('2014-11-01',periods=115)
    rng = np.random.default_rng(591)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.1*rng.normal(size=17*len(d))),jump=0.))
    x.jump = .2*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.eq(d[45]))]
    return x,names,d.to_numpy('datetime64[D]')


def grid(d):
    return {u:np.exp(np.arange(51)*.001)*30 for u in d}


def test_features():
    x,names,dates = fixture()
    x.loc[(x.ticker=='T04')&x.date.eq(pd.Timestamp(dates[69])),'rv'] = 0.
    g = grid(dates)
    axis = dates[70:90]
    def trial(data,gr):
        return f.features(o.trajectory(data,names,axis[0]),axis,gr)
    feat,mask,curve = trial(x,g)
    change = x.copy()
    change.loc[change.date>=pd.Timestamp(axis[-1]),'rv'] = 1.e8
    for other in (trial(change,{u:(a if u<axis[-1] else 4*a) for u,a in g.items()}),
                  trial(x[x.date<pd.Timestamp(axis[-1])],{u:a for u,a in g.items() if u<axis[-1]})):
        for a,b in zip((feat,mask,curve),other):
            np.testing.assert_array_equal(a,b)
    assert curve.shape==(20,17,23)
    assert feat[0,5,0]==1.
    assert not feat[11,0].any()
    assert not feat[12,0].any()
    a = f.training(x,names,axis,feat,curve)
    np.testing.assert_array_equal(a[0][3],dates[105:112])
    assert len(a[1][0])==20
    assert a[1][3][0]==dates[92]
    assert a[1][3][-1]==dates[111]
    other = x[~((x.ticker=='T00')&(x.date==pd.Timestamp(dates[91])))]
    b = f.training(other,names,axis,feat,curve)
    assert len(b[1][0])==20 and b[1][3][0]==dates[93]
    with pytest.raises(ValueError):
        f.estimate([b],names,dates[111])


def test_order():
    assert sorted(f.ORDER)==list(range(23))
    assert f.C.mean()==pytest.approx(0.)
    assert f.A[0]==1 and f.A[-1]==-1
    assert not np.allclose(f.A,-f.A[f.ORDER])


@pytest.mark.parametrize('n',[0,21,22,44])
def test_fit(n):
    rng = np.random.default_rng(598)
    x = rng.uniform(.2,.8,n)
    shapes = rng.uniform(.1,.8,(n,23))
    y = 2*shapes*(1+f.A/2)
    for a in [None,f.A]:
        b,norm = f.fit(x,a,shapes,y)
        assert (b>0)==(n>=22)
        assert f.fit(0.*x,a,shapes,y)[0]==0.
        assert f.fit(x,a,shapes,0.*y)[0]<=0.
        g,h = f.derivatives(b,x,f.A,shapes,y)
        def obj(beta):
            pi = f.normalized(shapes,beta*x[:,None]*f.A)
            return -(y*np.log(pi)/shapes.sum(axis=1,keepdims=True)).sum()+11*beta**2
        e = 1.e-4
        assert h>=22
        assert (obj(b+e)-obj(b-e))/(2*e)==pytest.approx(g,abs=1.e-7)
        assert (obj(b+e)+obj(b-e)-2*obj(b))/e**2==pytest.approx(h,abs=1.e-4)
        if a is not None and n>=22:
            assert abs(g)<=1.e-9


def test_mix():
    x = np.ones((3,17,16))
    x[1] = 0.
    data = np.ones((3,17,23))
    pars = {(i,s):.5 for i in range(17) for s in f.SPECS}
    profiles = f.issue(x,data,pars)
    for k in ('S','C','H','P','T','O'):
        np.testing.assert_allclose(profiles[k].sum(axis=2),23.)
        np.testing.assert_array_equal(profiles[k][1],data[1])
    assert profiles['S'][0,0,0]>profiles['S'][0,0,-1]
    assert profiles['C'][0,0,0]>profiles['C'][0,0,11]
    assert f.apply(data[0],-np.ones(17),f.A)[0,0]<1.
    pred = {k:v[:,:,22] for k,v in profiles.items()}
    pred['XP'] = data[:,:,22]
    assert len(list(f.effect(np.ones((3,17)),pred)))==2

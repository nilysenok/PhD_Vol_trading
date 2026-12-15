import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pair591 as p, state592 as f, screen592 as r


def fixture():
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.date_range('2014-11-01',periods=115)
    rng = np.random.default_rng(591)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.1*rng.normal(size=17*len(d))),jump=0.))
    x.jump = .2*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.eq(d[45]))]
    return x,names,d.to_numpy('datetime64[D]')


def test_variogram():
    x = np.exp(.01*np.arange(160))
    st = f.variogram(x)
    assert np.all(st[:,1]==160//(f.LAGS+1))
    np.testing.assert_allclose(st[:,2],0.,atol=1.e-20)
    x[44] = 0.
    assert f.variogram(x)[-1,0]==160-44-45
    for a in ((.01,.2,0.),(0.,0.,.5),(.1,0.,.12)):
        np.testing.assert_allclose(f.nnls(f.DESIGN,f.DESIGN@a)[0],a,atol=1.e-12)


def test_posterior():
    from scipy.integrate import quad
    for a,t,y in [(-8.,.3,.001),(1.,.04,5.),(0.,.1,.01)]:
        def moment(k):
            return quad(lambda x: x**k*np.exp(-.5*(x-a)**2/t-x-y*np.exp(-x)),
                        a-12*np.sqrt(t),a+12*np.sqrt(t),epsabs=1.e-13)[0]
        m,v = f.posterior(np.array([a]),np.array([t]),np.array([y]))
        mean = moment(1)/moment(0)
        np.testing.assert_allclose(m,mean,atol=1.e-7,rtol=0.)
        np.testing.assert_allclose(v,moment(2)/moment(0)-mean**2,atol=1.e-7,rtol=0.)


def test_limits():
    a = np.ones(5)
    v = np.array([0.,.2,.3,.04,1.e-7])
    m,c = f.posterior(a,v,np.array([2.,0.,np.nan,1.e50,1.e-40]))
    np.testing.assert_allclose(m[:3],[1.,.8,1.])
    np.testing.assert_array_equal(c[:3],v[:3])
    assert np.isfinite(m).all() and (c>=0.).all()


def test_preservation():
    state = np.array([.3,.1,.2,-.04,.5])[:,None,None]
    q,v = np.array([[.2]]),np.array([[.4]])
    for h in (1,5,22):
        advanced = state.copy()
        for j in range(h+1):
            advanced = f.update(advanced,q,v,np.array([np.nan]))
        l,z,ll,lz,zz = advanced
        target = np.exp(l+z+.5*(ll+zz+2*lz-v))
        np.testing.assert_allclose(f.forecast(state,v,h),target,rtol=1.e-14)


@pytest.mark.parametrize('h',[1,5,22])
def test_boundary(h):
    x,names,d = fixture()
    cut = d[72]
    def trial(panel):
        b = p.query(panel,d[72:93],names)['B']
        return f.predict(f.filter_block(panel,names,cut,d[72:93]),b,h)
    ref = trial(x)
    changed = x.copy()
    changed.loc[x.date>=pd.Timestamp(d[92]),'rv'] = 1.e8
    for test in (trial(changed),trial(x.loc[x.date<pd.Timestamp(d[92])])):
        for k in ref:
            np.testing.assert_array_equal(test[k],ref[k])
    scaled = x.assign(rv=x.rv*120)
    out = trial(scaled)
    for k in ref:
        np.testing.assert_allclose(out[k],120*ref[k],rtol=1.e-10)
    shifted = x.copy()
    shifted.loc[(x.ticker=='IRAO')&x.date.eq('2015-01-20'),'rv'] = 1.e8
    new = trial(shifted)
    for k in ref:
        np.testing.assert_array_equal(new[k],ref[k])
    y,tp = p.labels(x,d[43:47],names,h)
    assert tp[0,0]==d[43+h] and tp[0,2]==d[43+h+(43+h>=45)]
    assert np.isnan(y[2,2])
    with pytest.raises(ValueError):
        r.source('2019-12-31')


def test_cold():
    panel,names,d = fixture()
    res = f.filter_block(panel,names,d[10],d[10:20])
    assert not res[2].any()
    assert not res[3][1].any()
    b = p.query(panel,d[10:20],names)['B']
    for x in f.predict(res,b,5).values():
        np.testing.assert_array_equal(x,b)

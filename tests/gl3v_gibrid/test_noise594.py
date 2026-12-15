import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pair591 as p, noise594 as f, screen594 as r


def fixture():
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.date_range('2014-11-01',periods=115)
    rng = np.random.default_rng(591)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.1*rng.normal(size=17*len(d))),jump=0.))
    x.jump = .2*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.eq(d[45]))]
    return x,names,d.to_numpy('datetime64[D]')


@pytest.mark.parametrize('pos',[[1,11],[0,2,4,7,9,20],[1,2]])
def test_center(pos):
    n = len(pos)
    x = np.array(pos)
    d = abs(x[:,None]-x)
    M = np.eye(n)-1./n
    for k in f.LAGS:
        phi = f.PHI
        mat = [np.maximum(k-d,0),2*phi**d-phi**abs(d-k)-phi**(d+k),2*(d==0)-(d==k)]
        np.testing.assert_allclose(f.trace_row(x,k),[np.trace(M@a)/n for a in mat],atol=1.e-13)


def test_channels():
    time = np.datetime64('2014-12-01T10:00')+np.arange(12)*np.timedelta64(10,'m')
    price = np.arange(10.,22.)
    np.testing.assert_array_equal(f.channels(time[:8],price[:8]),f.channels(time,price))
    assert np.isnan(f.channels(time[:7],price[:7])).all()
    assert np.isnan(f.channels(time,np.ones(12))).all()
    shifted = time.copy()
    shifted[5:] += np.timedelta64(10,'m')
    assert np.isnan(f.channels(shifted,price)).all()
    after = time[8:]+np.timedelta64(1,'D')
    d,v = f.grid(np.r_[time[:8],after],price)
    assert len(d)==2 and np.isnan(v[1]).all()
    assert f.channels(time,price)[0]==pytest.approx(
        np.log((np.log(11./10)**2+np.log(17./16)**2)/2))


def test_measurement():
    from scipy.integrate import quad
    a = np.zeros((1,11))
    V = np.full_like(a,.12)
    alpha = np.ones_like(a)
    alpha[:,4] = 4.
    e = np.array([.5])
    y = np.full_like(a,1.3)
    m,v = f.posterior(a,V,y,alpha,e)
    def moment(k):
        return quad(lambda x: x**k*np.exp(-.5*x**2/.12-4*(x+1.3*np.exp(-x))),
                    -10.,10.,epsabs=1.e-15)[0]
    u = moment(1)/moment(0)
    np.testing.assert_allclose(m[0,4],u,atol=1.e-8)
    np.testing.assert_allclose(v[0,4],moment(2)/moment(0)-u**2,atol=1.e-8)
    assert m[0,6]==pytest.approx(.12/.62*(np.log(1.3)+.25))
    assert v[0,6]==pytest.approx(.12*.5/.62)
    expm,expv = f.prior.posterior(a,V,y)
    np.testing.assert_allclose(m[0,0],expm[0,0])
    np.testing.assert_allclose(v[0,0],expv[0,0])
    m,v = f.posterior(a,V,0*y,alpha,e)
    assert m[0,4]==-.48 and m[0,6]==0. and v[0,6]==.12
    ans = [f.shape(e)[0] for e in [1.e-5,.1,np.pi**2/6,1.e6]]
    assert ans[2]==pytest.approx(1.) and np.all(np.diff(ans)<0)


def test_cov():
    rng = np.random.default_rng(594)
    a,b,u = rng.normal(size=(3,101))
    y = np.exp(u)
    y[50] = 0.
    ab = np.column_stack((a+u,b+u))
    assert f.moments(y,ab)[0][-1]['n']==12
    for r,s in zip(f.moments(y,ab)[0],f.moments(y,ab[:,::-1])[0]):
        assert r['C']==pytest.approx(s['cov'])
    for row in f.moments(y,np.column_stack((u,u)))[0]:
        assert row['W']==0 and row['C']==pytest.approx(row['D'])
    empty = np.full_like(ab,np.nan)
    (q,v,_,_),_,_ = f.fit([y],[empty])
    np.testing.assert_allclose(q[0,7:],q[0,0])
    np.testing.assert_allclose(v[0,7:],v[0,0])


def test_boundary():
    x,names,dates = fixture()
    cut = dates[75]
    query = dates[75:95]
    def trial(panel):
        proxy = {n:np.log(np.c_[z.rv,z.rv*2]) for n,z in panel.groupby('ticker')}
        base = p.query(panel,query,names)['B']
        r = f.filter_block(panel,names,cut,query,proxy)
        for h in (1,5,22):
            yield f.predict(r,base,h)
    ref = list(trial(x))
    changed = x.copy()
    changed.loc[x.date>=pd.Timestamp(query[-1]),'rv'] = 1.e8
    for test in (trial(changed),trial(x.loc[x.date<pd.Timestamp(query[-1])])):
        for a,b in zip(ref,test):
            for k,v in a.items():
                np.testing.assert_allclose(v,b[k],atol=1.e-14,rtol=1.e-10)
    with pytest.raises(ValueError):
        r.bars(None,names,'2019-12-31')

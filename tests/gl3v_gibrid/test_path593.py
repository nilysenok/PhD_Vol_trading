import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pair591 as p, path593 as f, screen593 as r


def fixture():
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.date_range('2014-11-01',periods=115)
    rng = np.random.default_rng(591)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.1*rng.normal(size=17*len(d))),jump=0.))
    x.jump = .2*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.eq(d[45]))]
    return x,names,d.to_numpy('datetime64[D]')


def test_exact():
    a = np.array([np.nextafter(1.,0.),np.nextafter(1.,2.),1.,1.])
    z = f.metrics(a,1.)
    assert z[0]==1./3 and z[2]==-.25 and z[3]>0
    np.testing.assert_array_equal(z,f.metrics(a*256,256.))
    assert f.path_stats([1,4,8],2,1)[2]==f.Q(1,2)
    assert f.path_stats([1,2,4],2,1)[0]==0
    assert f.path_stats([2,4,8],2,1)[1]==0
    np.testing.assert_array_equal(f.metrics([2,2,2],2.),np.zeros(16))


def test_reversal():
    x = [11,5,7,9,13,14]
    K = 8
    q = [f.Q(x[0]*x[-1],a) for a in x[::-1]]
    assert [q[0]*q[-1]/a for a in q[::-1]]==x
    a = f.path_stats(x,K,1)
    b = f.path_stats(x[::-1],K,1)
    assert a[3]==-b[3] and a[2]==b[2]
    z = f.metrics(x,K)
    s = f.path_stats(q,K,1)
    np.testing.assert_allclose(z[2:5],[float((i+j)/2) for i,j in zip(a[1:],s[1:])])
    assert f.path_stats(x,x[0]*x[-1],K)[2]==s[2]


def test_clock():
    d = np.datetime64('2015-01-19T10:00')
    for gaps,reason in [([0,1,2,4,5,6],'ok'),([0,1,3,4,5],'late'),([0,2,3],'short')]:
        t = d+np.array(gaps)*np.timedelta64(10,'m')
        assert f.day_features(t,np.ones(len(t)),2.,False)[0]==reason
    t = np.concatenate([t+np.timedelta64(i,'D') for i in range(3)])
    assert f.features(t,np.ones(len(t)),'IRAO')[1].tolist()==['first','break','break']


def test_gradient():
    rng = np.random.default_rng(593)
    x = rng.normal(size=(90,23))
    y = rng.exponential(size=90)
    b,v = rng.normal(size=(2,23))*.1
    val,grad,hess = f.objective(x,y,b)
    assert np.linalg.eigvalsh(hess).min()>=22.-1.e-12
    eps = 1.e-5
    a,g,_ = f.objective(x,y,b+eps*v)
    z,j,_ = f.objective(x,y,b-eps*v)
    np.testing.assert_allclose((a-z)/(2*eps),np.sum(grad*v),atol=1.e-8)
    np.testing.assert_allclose((g-j)/(2*eps),hess@v,atol=1.e-8)
    assert f.solve(x,y)[1]<1.e-9
    assert not f.solve(x[:0],y[:0])[0].any()


@pytest.mark.parametrize('h',[1,5,22])
def test_time(h):
    x,names,dates = fixture()
    cut,query = dates[70],dates[90]
    days = dates[24:91]
    def trial(panel):
        paths = {}
        for name,z in panel.groupby('ticker'):
            d = z.date.to_numpy('datetime64[D]')
            t = (d[:,None]+np.arange(4)*np.timedelta64(10,'m')).ravel()
            y = (np.sqrt(z.rv.to_numpy())[:,None]*np.array([.99,1.,1.02,1.])).ravel()
            paths[name] = f.features(t,y,name)
        design = f.design(panel,days,names,paths)
        return f.predict(panel[panel.date<pd.Timestamp(cut)],days,names,h,cut,design)
    ref = trial(x)
    change = x.copy()
    change.loc[change.date>=pd.Timestamp(query),'rv'] = 1.e5
    for test in (trial(change),trial(x.loc[x.date<pd.Timestamp(query)])):
        assert ref[1:]==test[1:]
        for rule in f.RULES:
            np.testing.assert_array_equal(ref[0][rule],test[0][rule])
    assert max(a['last'] for a in ref[1])<str(cut)
    with pytest.raises(ValueError):
        r.candles('2019-12-31',names,'bad',[])

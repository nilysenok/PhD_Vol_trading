"""K567 temporal, slope and output invariants on synthetic calendars."""
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug564_566 as m


def example():
    rng = np.random.default_rng(35865)
    labels = sorted(set(m.mass.BASE+m.paths.COLUMNS))
    a = pd.DataFrame(rng.normal(size=(500,len(labels))),columns=labels)
    a['ticker'] = np.repeat(list('ABCDE'),100)
    a['date'] = np.tile(pd.date_range('2015-01-01',periods=100),5)
    a['tp'] = a.date+pd.Timedelta(days=22)
    a[list(m.paths.OK.values())] = 1.
    y = np.exp(a[m.paths.X[5]]*.6+rng.normal(size=len(a)))
    return a.assign(B=1.,y=y,jump=.5*y,h=22,drop_train=False)


def test_rollout_cutoff():
    g = example()
    cut = g.tp.iloc[60]
    q = g.iloc[75:95].copy()
    def train(x):
        return m.panel(m.mem.mature((None,x,None),cut))['A'][1]
    ref = train(g)
    g.loc[g.tp>=cut,['y','jump',*m.mass.BASE,*m.paths.X.values()]] = 1.e8
    for s in [train(g),train(g[g.tp<cut].copy())]:
        assert ref[:3]==s[:3]
        for k,label in ref[3]:
            np.testing.assert_array_equal(m.predict(q,s,k,label)[0],m.predict(q,ref,k,label)[0])


def test_support(monkeypatch):
    x = example()
    g = x[x.ticker=='A'].copy()
    assert m.sample(g.iloc[:21])==(21,None)
    g.loc[21:,m.paths.OK[63]] = 0.
    assert (63,'P') not in m.panel(g)['A'][1][3]
    assert not m.panel(g.assign(jump=g.y))['A'][1][3]
    z = m.panel(g.assign(y=0.,jump=0.))['A'][1]
    assert z[0]==z[1]==11./122
    params = m.panel(x)['A']
    monkeypatch.setattr(m.mem,'fallback',lambda *args:(np.full(len(g),.7),params))
    v,rows = m.adjust(g,22,(None,None),True)
    assert rows[-1]['available']==21 and v.index.equals(g.index)
    assert v.loc[21:,63].eq(v.loc[21:,'v0']).all()
    with pytest.raises(ValueError):
        m.sample(g.assign(jump=-1.))


def test_fixed_receiver():
    g = example()
    for k in m.K:
        g.loc[g.ticker=='A',m.paths.X[k]] = 3.
    params = m.panel(g)['A'][1]
    for k in m.K:
        _,beta,_,b = params[3][k,'P']
        assert b==0. and beta[-1]==0.
        np.testing.assert_allclose(m.predict(g,params,k,'P')[0],m.predict(g,params,k,'V')[0],
                                   atol=1e-14,rtol=1e-12)


def test_augmented_solve():
    frame = example()
    s = m.panel(frame)['A'][1]
    g = frame[frame.ticker=='A']
    r = g.y.to_numpy()/g.B.to_numpy()/(s[0]+s[1])
    z = (r-1)/(1+r)
    for (k,label),(par,beta,resid,b) in s[3].items():
        names = m.fields(k,label)
        a = m.normalize(g[names[:len(beta)]].to_numpy(),par)[0]
        w = (1+r)/2
        lhs = np.vstack((a*np.sqrt(w[:,None]),np.sqrt(22.)*np.eye(len(beta))))
        rhs = np.r_[np.sqrt(w)*z,np.zeros(len(beta)-1),b*np.sqrt(22.)]
        check = np.linalg.lstsq(lhs,rhs,rcond=None)[0]
        np.testing.assert_allclose(check,beta,atol=1.e-14,rtol=1.e-12)
        assert resid<1.e-9
        y = m.predict(g,s,k,label)[0]
        t = np.sum(a*check,axis=1)
        np.testing.assert_allclose(y,(s[0]+s[1])*(np.hypot(1.,t)+t)**2,rtol=1.e-12,atol=1.e-14)


def test_lag_and_missing_personal_day(monkeypatch):
    q = pd.DataFrame(dict(ticker=list('AAABB'),date=pd.to_datetime([
        '2016-01-01','2016-01-03','2016-01-04','2016-01-02','2016-01-03'])))
    monkeypatch.setattr(m.paths,'features',lambda raw,bars:raw[['date']])
    out = m.lag(q,{})
    assert out.date.isna().tolist()==[True,False,False,True,False]
    assert out.date.dropna().tolist()==q.date.iloc[[0,1,3]].tolist()

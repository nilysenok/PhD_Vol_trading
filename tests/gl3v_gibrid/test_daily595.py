import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pair591 as p, daily595 as f, screen595 as r


def fixture():
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.date_range('2014-11-01',periods=115)
    rng = np.random.default_rng(591)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.1*rng.normal(size=17*len(d))),jump=0.))
    x.jump = .2*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.eq(d[45]))]
    return x,names,d.to_numpy('datetime64[D]')


def test_move():
    # 2e9*(b-a)/(a+b) = ±1/2 or ±3/2 exactly.
    for i,ans in ((1,0),(3,2)):
        a,b = 4*10**9-i,4*10**9+i
        assert f.move(a,b)==ans and f.move(b,a)==-ans
    assert f.move(1.,1.)==0


def test_signals():
    t = np.datetime64('2015-01-19T10:00')+np.arange(5)*np.timedelta64(10,'m')
    price = np.array([4.,8.,4.,8.,4.])
    row,counts = f.daily(t,price)
    assert row[:4]==[0,0,1,0] and row[-2]==row[-1] and counts==(4,0,4)
    t[2:] += np.timedelta64(1,'h')
    _,counts = f.daily(t,price)
    assert counts==(3,1,3)
    assert f.daily(t,np.ones(5))[0]==[None]*6
    vals = [row]*6
    assert (f.lagged(vals)[6]==0).all()
    vals[2] = [None]*6
    assert (f.lagged(vals)[6]==-1).all()
    dt = np.concatenate([t+np.timedelta64(j,'D') for j in range(10)])
    px = np.tile(price,10)
    dates,g,obs,_ = f.series(dt,px,'IRAO')
    assert obs[1]==[None]*6 and (g[7]==-1).all()
    assert (g[8]==0).all()
    px[dt>=dates[8]] *= 2.
    short = f.series(dt[:40],px[:40],'IRAO')
    np.testing.assert_array_equal(short[1],g[:9])


def test_support():
    flags = np.repeat((np.arange(44)%2)[:,None],6,axis=1)
    stats = np.column_stack((np.ones(44),np.arange(44)*.01))
    est,ok,_ = f.train(stats,flags)
    assert ok.all() and not f.train(stats[:-1],flags[:-1])[1].any()
    alt = f.train(stats,1-flags)[0]
    np.testing.assert_array_equal(alt[:,[1,0,3,2,4]],est)
    z = np.tile(stats,(6,1))
    z[:,1] = -1.
    assert (f.train(z,np.tile(flags,(6,1)))[0]==22).all()
    np.testing.assert_array_equal(f.assign((est[None],ok[None]),np.full((1,6),-1)),1.)


def test_law():
    # Gaussian quadrature for eta, two equiprobable multiplier values with variance 1/4.
    a,v = -.5,.2
    eta = a+np.sqrt(v)*f.old.R
    r = np.exp(eta[:,None]-a-v/2)*np.array([.5,1.5])
    z = np.exp(-v)*r*r-1
    assert np.average(z.mean(axis=1),weights=f.old.W)==pytest.approx(.25)
    state = np.array([.3,.1,.2,-.04,.5])[:,None,None]
    q,v = np.array([[.2]]),np.array([[.4]])
    obs = np.array([3.])
    ref = f.old.update(state,q,v,obs)
    own,a,V = f.advance(state,q,v,np.ones_like(q),obs)
    np.testing.assert_allclose(own,ref)
    for k in (.2,22.):
        changed,b,U = f.advance(state,q,v,np.full_like(q,k),obs)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(V,U)
        nxt = f.advance(changed,q,v,np.ones_like(q),obs)[0]
        assert not np.allclose(nxt,f.old.update(ref,q,v,obs))
    low = f.advance(state,q,v,np.ones_like(q),np.zeros(1))[0]
    assert np.isfinite(low).all()


def test_causality():
    x,names,dates = fixture()
    cut = dates[75]
    query = dates[75:95]
    def trial(panel):
        prior = f.initial(panel,names,cut)
        flags,archive = {},{}
        for t,z in panel.groupby('ticker'):
            flags[t] = np.repeat((np.arange(len(z))%2)[:,None],6,axis=1)
            n = sum(z.date<pd.Timestamp(cut))
            archive[t] = np.column_stack((np.ones(n),np.arange(n)*.01))
        return f.runblock(panel,names,cut,query[-1],query,archive,flags,prior)
    ref = trial(x)
    change = x.copy()
    change.loc[change.date>=pd.Timestamp(query[-1]),'rv'] = 1.e8
    for test in (trial(change),trial(x[x.date<pd.Timestamp(query[-1])])):
        np.testing.assert_array_equal(ref[0],test[0])
        for h in (1,5,22):
            np.testing.assert_array_equal(f.old.forecast(ref[0],ref[1],h),
                                          f.old.forecast(test[0],test[1],h))
    other = trial(change)
    for k in names:
        np.testing.assert_array_equal(ref[3][k][:-1],other[3][k][:-1])
    with pytest.raises(ValueError):
        r.candles(None,names,'2019-12-31','bad',[])

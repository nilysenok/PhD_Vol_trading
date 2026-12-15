"""K574 synthetic checks before reading the panels."""
from itertools import combinations
from math import log
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import cross571 as c, wait571 as m, krug564_566 as runner


def test_steps():
    p = [1.,2.,16.,16.,16.,8.,8.]
    assert c.crossings(p,log(2.))==[(1,1,0.),(1,1,1.-log(2.)/log(8.)),(3,-1,0.)]
    d = c.observed(p,log(2.))
    assert d['slots']==6 and d['exits']==3 and d['censor']==1
    assert d[c.X[5]]==pytest.approx(.32)
    assert d[c.X[22]]==pytest.approx(log(2.)) and d[c.T[22]]==-d[c.X[22]]
    assert d[c.X[63]]==pytest.approx(-2*log(2.)/27)
    assert d[c.T[63]]==pytest.approx(-2*log(2.)/27)
    assert c.observed([],1.)==c.observed([2,2,2],1.)=={}
    d = c.observed([1,2,4,8],log(2.))
    assert d[c.X[63]]==d[c.X[5]]==d[c.T[5]]==0. and c.OK[22] not in d


def test_uniform_composition():
    for s in range(1,10):
        for n in range(1,s+1):
            values = []
            for splits in combinations(range(1,s),n-1):
                lengths = np.diff([0,*splits,s])
                values.append(lengths.var()/lengths.mean()**2)
            assert np.mean(values)==pytest.approx(c.composition(n,s),abs=1.e-14)


def test_runs():
    t = pd.date_range('2014-12-01 10:00',periods=9,freq='10min')
    b = pd.DataFrame(dict(timestamp=t.delete([3,7]),close=[1,2,3,7,5,4,2]))
    assert c.longest(b)[t[0].normalize()]==[1,2,3]
    assert c.longest(b.iloc[1:])[t[0].normalize()]==[7,5,4]
    with pytest.raises(ValueError):
        c.longest(b.iloc[::-1])
    with pytest.raises(ValueError):
        c.longest(pd.concat([b,b.tail(1)]))
    with pytest.raises(ValueError):
        c.longest(b.assign(close=np.nan))


def test_feature_prefix():
    days = pd.date_range(c.BREAK-pd.Timedelta(days=30),periods=80)
    g = pd.DataFrame(dict(ticker='IRAO',date=days,rv=.0022))
    t = [d+pd.Timedelta(minutes=10*j) for d in days for j in range(6)]
    b = pd.DataFrame(dict(timestamp=t,close=np.tile([1.,1.02,1.05,1.01,1.008,1.03],len(g))))
    def lag(x,y):
        return runner.lag(x,{'IRAO':y},c)
    ref = lag(g,b)
    ok = ref[c.OK[22]]
    assert ok.iloc[1:23].eq(0.).all() and ok.iloc[23:31].eq(1.).all()
    assert ok.iloc[31:54].eq(0.).all() and ok.iloc[54:].eq(1.).all()
    d = days[64]
    pd.testing.assert_frame_equal(lag(g[g.date<=d],b[b.timestamp<d]),ref.iloc[:65])
    g.loc[g.date>=d,'rv'] = 1.e7
    b.loc[b.timestamp>=d,'close'] = 8.
    pd.testing.assert_frame_equal(lag(g,b).iloc[:65],ref.iloc[:65])
    g.rv = 0.
    assert lag(g,b).iloc[1:].eq(0.).all(axis=None)


def test_support_and_freeze():
    rng = np.random.default_rng(574)
    cols = sorted(set(runner.mass.BASE+m.COLUMNS))
    g = pd.DataFrame(rng.normal(size=(280,len(cols))),columns=cols)
    g['date'] = pd.date_range('2015-01-01',periods=280)
    g[list(m.OK.values())] = 1.
    g[m.X[5]] = g[m.W[5][0]]
    y = np.exp(g[m.X[63]]+rng.normal(size=len(g)))
    g = g.assign(tp=g.date+pd.Timedelta(days=22),h=22,y=y,B=1.,jump=.2*y,drop_train=False,ticker='A')
    cut = g.tp.iloc[220]
    def prior(frame):
        return runner.panel(runner.mem.mature((None,frame,None),cut),m)['A'][1]
    ref = prior(g)
    test = g.loc[g.date.ge(cut)].copy()
    g.loc[g.tp.ge(cut),['y','jump',*cols]] = 1.e8
    for frame in (g,g.loc[g.tp<cut]):
        s = prior(frame)
        level = test.B.to_numpy()*(s[0]+s[1])
        for k in runner.K:
            for tag in ('P','V','T'):
                out = runner.predict(test,s,k,tag,m)[0]
                np.testing.assert_array_equal(out,runner.predict(test,ref,k,tag,m)[0])
                assert (abs(np.log(out/level))<=1.+1.e-14).all()
                if tag=='V' or (k==5 and tag=='P'):
                    np.testing.assert_array_equal(out,level)

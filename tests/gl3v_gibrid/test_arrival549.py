import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug549_551 as m


def test_update_and_scaling():
    d,o,mid = np.random.default_rng(550).uniform(.05,3,(3,100))
    w = m.incoming(d,o,mid)
    np.testing.assert_array_equal(w[:,2],np.sign(abs(d-mid)-abs(o-mid)))
    np.testing.assert_allclose(w,m.incoming(d*1.e-9,o*1.e-9,mid*1.e-9),atol=1.e-14)
    np.testing.assert_allclose(22*((d+21*mid)/22-(o+21*mid)/22),d-o,atol=1.e-14)
    assert (m.incoming(d,d,mid)[:,2:]==0).all()


def test_zero_loss_and_ties():
    f = np.array([[1.,2.,3.],[2.,1.,.5]])
    y = np.array([0.,1.])
    r = m.relative_loss(f,y)
    np.testing.assert_allclose(r[0],np.log(f[0]))
    a = 1/f[1]
    loss = a-np.log(a)-1
    np.testing.assert_allclose(r[1],loss-loss[0])
    np.testing.assert_array_equal(m.choose(np.array([[0.,-1.e-12,0.],[0.,-2.e-12,-2.e-12]])),[0,1])
    with pytest.raises(ValueError):
        m.choose(np.array([1.,np.nan]))


def data(n=370):
    index = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),
        pd.date_range('2014-06-01',periods=n)],names=m.KEY)
    x = index.to_frame(index=False)
    x['rv'] = np.random.default_rng(549).lognormal(size=len(x))
    return x


def build(x):
    g = m.day.design(x)
    for name in m.mix.edge.COMMON[:3]:
        g[name] = .5
    g = g.join(m.contrasts(g))
    z = m.day.labels(g).merge(g[m.KEY+m.FEATURES[1:]],on=m.KEY)
    return g,z,None


def test_two_stages_and_gap():
    x = data()
    cut = x.date[340]
    g = m.mature(build(x),cut).query("ticker=='A' and h==22").copy()
    split = cut-pd.Timedelta(days=126)
    assert (m.stages(g,cut)[:2]==(169,104))
    original = m.stages(g,cut)
    g.loc[g.tp.ge(split)&g.date.lt(split),'y'] *= 1e9
    for a,b in zip(original,m.stages(g,cut)):
        np.testing.assert_array_equal(a,b)
    g.loc[g.date.ge(split),'y'] *= 1e9
    np.testing.assert_array_equal(original[2],m.stages(g,cut)[2])
    assert m.estimate(g.iloc[:21],cut)[2] is None
    with pytest.raises(ValueError):
        m.stages(g,cut-pd.Timedelta(days=1))


def test_other_calendar():
    x = data(55)
    q = x.date[40]
    x = x[~((x.ticker=='C')&x.date.eq(x.date[39]))].copy()
    def row():
        g = build(x)[0]
        return g.loc[g.date.eq(q)&g.ticker.eq('A')].iloc[0]
    prev = row()
    x.loc[(x.ticker=='A')&(x.date<q),'rv'] = .3
    assert row().other22==prev.other22
    x.loc[(x.ticker=='C')&x.date.eq(x.date[38]),'rv'] = 1.e8
    assert row().other22!=prev.other22
    x.loc[(x.ticker=='C')&x.date.eq(x.date[38]),'rv'] = 0.
    assert np.isnan(row().other22)


def test_cut_and_missing():
    x = data()
    cut = x.date[340]
    def at(panel):
        table = build(panel)
        fitted = m.fit(table,cut)
        request = table[0].loc[table[0].date.eq(cut),m.KEY+m.FEATURES].copy()
        request.loc[request.ticker=='A','other22'] = np.nan
        return [m.adjust(request,h,fitted)[0].reset_index(drop=True) for h in m.day.HS]
    old = at(x)
    assert all(len(frame)==17 and np.isfinite(frame).all(axis=None) for frame in old)
    for frame in old:
        assert all(frame.loc[0,k]==frame.loc[0,0] for k in m.K)
        assert frame[63].ne(frame[0]).any()
    x.loc[x.date.ge(cut),'rv'] *= 10000.
    for q in (x,x[x.date<=cut]):
        for a,b in zip(old,at(q)):
            pd.testing.assert_frame_equal(a,b,check_exact=True)


def test_neutral():
    w = np.random.default_rng(789).normal(size=(30,5))
    w[:,2] = 0.
    r = np.random.default_rng(6).normal(size=(30,3))
    fits = [m.ridge(z,r) for z in m.designs(w)]
    assert (fits[1][2][-1]==0).all()
    ids = m.actions(w,r.mean(0),fits)
    np.testing.assert_array_equal(ids[:,0],ids[:,1])

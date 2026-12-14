from itertools import permutations
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import timing551 as a


def test_slots():
    x = np.ones((5,51))
    x[:,25] = np.nan
    x[1,:13] = np.nan
    x[2,:14] = np.nan
    x[3] = 0.
    x[4,26:] *= 2.
    out = a.paired(x,x)
    np.testing.assert_allclose(out[:2],[[.5,.5,.02],[.5,.5,1/24]])
    assert np.isnan(out[2:4]).all()
    assert out[4,0]==2/3
    x[:,25] = 100000.
    np.testing.assert_allclose(out,a.paired(x*123,x*.2),equal_nan=True)
    x[1,26:39] = 10000.
    np.testing.assert_array_equal(out[1],a.paired(x,x)[1])


def test_shift():
    dates = pd.date_range('2014-06-02',periods=3)
    time = pd.date_range('2014-06-02 10:00',periods=51,freq='10min')
    bars = pd.DataFrame(dict(timestamp=time,open=1.,close=1.1,volume=1.))
    x = a.session(bars,dates)
    assert np.isfinite(x[1]).all() and np.isnan(x[[0,2]]).all()
    bars[['open','close']] *= 100.
    bars.volume /= 100.
    np.testing.assert_allclose(x,a.session(bars,dates),equal_nan=True)


def test_delete_one():
    rng = np.random.default_rng(551)
    r = np.linspace(-1.,3.,1000)
    for n in (1,2,12,100):
        z = rng.normal(size=n)
        z[0] = 20.
        act,veto = a.respond(r,np.ones(len(r),bool),a.correction(z),True)
        primary = a.decision(r+z.sum()/(22+n))
        all_ids = [a.decision(r+np.delete(z,i).sum()/(21+n)) for i in range(n)]
        expected = np.where(np.all(np.array(all_ids)==primary,axis=0),primary,0)
        np.testing.assert_array_equal(act,expected)
        assert veto==(expected!=primary).sum()
    assert a.correction(np.zeros(0)) is None
    np.testing.assert_array_equal(a.decision(np.array([1.,0.,2.])),[0,2,1])


def test_placebo():
    r = np.arange(1.,5.)
    act = np.array([1,1,0,2])
    own,c = a.placebo(r,act)
    loss = a.losses(r)
    np.testing.assert_allclose(c,np.mean([loss[np.arange(4),p] for p in permutations(act)],axis=0))
    u,v = a.placebo(r,act*0+2)
    np.testing.assert_array_equal(u,v)
    assert not np.allclose(own,c)


def test_block_and_missing():
    x = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),
        pd.date_range('2014-06-01',periods=370)],names=a.KEY).to_frame(index=False)
    gen = np.random.default_rng(551)
    x['rv'] = gen.lognormal(size=len(x))
    x[a.FLOW] = gen.uniform(size=(len(x),3))
    cut = x.date[340]
    def at(panel):
        g = a.day.design(panel).merge(panel[a.KEY+a.FLOW],on=a.KEY)
        for name in a.mem.mix.edge.COMMON[:3]:
            g[name] = .5
        g = g.join(a.mem.contrasts(g))
        z = a.day.labels(g).merge(g[a.KEY+a.FEATURES[1:]],on=a.KEY)
        fitted = a.fit((g,z,None),cut)
        request = g[g.date.eq(cut)][a.KEY+a.FEATURES].copy()
        request.loc[request.ticker=='A','late_turn'] = np.nan
        return [a.adjust(request,h,fitted)[0].reset_index(drop=True) for h in a.day.HS]
    old = at(x)
    for frame in old:
        assert frame.iloc[0].nunique()==1
        assert np.isfinite(frame).all(axis=None)
        assert frame.v0.ne(frame[0]).any()
    x.loc[x.date.ge(cut),'rv'] *= 1e4
    x.loc[x.date.gt(cut),a.FLOW] = np.nan
    for q in (x,x[x.date<=cut]):
        for u,v in zip(old,at(q)):
            pd.testing.assert_frame_equal(u,v,check_exact=True)

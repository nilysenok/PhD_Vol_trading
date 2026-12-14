import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid import episode520 as m


def panel():
    d = pd.date_range('2014-06-01',periods=122)
    x = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),d],names=m.KEY).to_frame(index=False)
    x['rv'] = 1.
    return x


def test_hysteresis():
    v = [5,1,4,10,1.1,4,5,1,6,0,np.nan,6,1]
    b = [1]*4+[2]*3+[1]*6
    a = list(m.spell(v,b,[False]*len(v)))
    assert [r[0] for r in a]==[-2,-1,-1,0,1,2,3,-1,0,-1,-2,-2,-1]
    assert sum(r[2] for r in a)==1 and a[6][1:]==(1,1)


def test_age_and_transfer():
    a = panel()
    a.loc[30:32,'rv'] = [5.,2.,6.]
    x = m.dataset(a)[0]
    assert np.isnan(x.others[31]) and x.others[31+122]==1/16
    assert x.others[33+122]==0 and x.repeat[33]==np.log(2)
    assert np.isnan(m.dataset(a.drop(index=30))[0].others[31+122-1])
    table,stats = m.risks(x,x.date[33])
    assert stats[0]==dict(ticker='A',R=2,E=0,starts=1,repeats=1,censored=1)
    assert table['A'][1]==0.
    _,complete = m.risks(x,x.date[34])
    assert complete[0]['E']==1 and complete[0]['censored']==0
    x.loc[32,'current'] = -2
    _,censored = m.risks(x,x.date[33])
    assert censored[0]['censored']==1


def test_survival():
    rates = np.array([.5,.25,1.]),.2
    out = m.survival(np.array([np.nan,-1,0,1,3]),1,rates)
    np.testing.assert_allclose(out,[np.nan,np.nan,.375,0,.64])
    assert np.isnan(m.survival(np.array([2]),22,([],np.nan))).all()
    np.testing.assert_allclose(m.survival(np.array([1]),22,([],0.2)),[.8**23])


def test_truncation():
    a = panel()
    cut = a.date[112]
    a.rv = np.random.default_rng(520).lognormal(size=len(a))
    def run(z):
        d = m.dataset(z)
        q = d[0].loc[d[0].date.eq(cut)]
        model = m.fit(d,cut)
        return pd.concat([m.adjust(q,h,model)[0].set_axis(q.ticker) for h in m.HS]),model
    p,baseline = run(a)
    for b in (a[a.date<=cut],a.assign(rv=a.rv.where(a.date<cut,0))):
        q,mod = run(b)
        pd.testing.assert_frame_equal(p,q,check_exact=True)
        assert mod[-1]==baseline[-1] and mod[2]==baseline[2]
    single = m.fit(m.dataset(panel()),cut)
    assert all(v[2]==0 for v in single[2].values())

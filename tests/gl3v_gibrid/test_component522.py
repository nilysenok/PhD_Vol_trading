import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid import krug522_524 as m


def example():
    dates = pd.date_range('2014-06-01',periods=122)
    p = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),dates],names=m.KEY).to_frame(index=False)
    rg = np.random.default_rng(522)
    p['rv'] = rg.lognormal(size=len(p))
    p['boundary'] = rg.uniform(size=len(p))*p.rv
    p['intra'] = p.rv-p.boundary
    for name in m.PARTS[2:]:
        p[name] = p.rv/4
    return p.drop(index=27)


def test_cut():
    a = example()
    cut = a.date.iloc[109]
    def run(x):
        data = m.dataset(x)
        q = data[0].loc[data[0].date.eq(cut)]
        pars = m.fit(data,cut)
        return pd.concat([m.adjust(q,h,pars)[0].set_axis(q.ticker) for h in m.HS])
    p = run(a)
    for b in (a[a.date<=cut],a.copy()):
        if len(b)==len(a):
            b.loc[b.date>=cut,m.PARTS+['rv']] *= 10.
        pd.testing.assert_frame_equal(p,run(b),check_exact=True)
    np.testing.assert_allclose(p[22],p[0],rtol=1.e-14)
    assert (abs(p[5]-p[63])>1.e-12).any()


def test_dates():
    a = example()
    x,g,z = m.dataset(a)
    b = g[(g.ticker=='A')&(g.h==5)].iloc[0]
    assert b.tp==a.date.iloc[27] and b.boundary==a.boundary.iloc[27]
    with pytest.raises(ValueError):
        m.dataset(a.assign(intra=0.))
    for c in m.PARTS+['rv']:
        assert bool(b['above_'+c])==(a[c].iloc[21]>a[c].iloc[:22].mean())


def test_calibration():
    i,s = np.array([0,0,1]),np.array([1,0,1])
    r = np.array([1.,0.,3.])
    np.testing.assert_allclose(m.calibrate(i,s,r,1,3),
        m.calibrate(i,s,r*.9,2,3)+m.calibrate(i,s,r*.1,2,3))
    assert m.calibrate(i,s,r,1,3)[2,1]==(4+22)/24
    assert (m.calibrate(i,s,r,1,3)>0).all()

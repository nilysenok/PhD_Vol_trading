import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid.memory517 import dataset,parameters,adjust,sums


def panel():
    a = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),pd.date_range('2014-06-01',periods=310)],names=['ticker','date']).to_frame(index=False)
    a['rv'] = np.random.default_rng(517).lognormal(size=len(a))
    return a


def test_cut():
    a = panel()
    cut = a.date.iloc[295]
    def run(b):
        x,z = dataset(b)
        g = x[x.date.eq(cut)]
        pars = parameters(z,cut,x.ticker.unique())
        assert pars.J.min()>=3 and pars.trust.max()>0
        pd.testing.assert_frame_equal(pars,parameters(z[z.tp<cut],cut,x.ticker.unique()))
        return adjust(g,22,pars).set_axis(g.ticker)
    before = run(a)
    for b in (a[a.date<=cut],a.assign(rv=a.rv.where(a.date<cut,0))):
        pd.testing.assert_frame_equal(before,run(b),check_exact=True)


def test_lag():
    a = panel()
    a.loc[33,'rv'] = 0.
    x,z = dataset(a.drop(index=31))
    assert x.loc[33:54,'B'].isna().all()
    assert z.y.eq(0.).sum()==3
    assert z[z.h.eq(0)].tp.eq(z[z.h.eq(0)].date).all()
    for h in (0,1,5,22):
        g = z[(z.ticker=='A')&(z.h==h)&(z.date==a.date[30])].iloc[0]
        assert g.X==np.log(a.rv[29]) and g.y==a.rv[30+h+int(h>0)]


def test_constant():
    x,z = dataset(panel().assign(rv=1.))
    assert sums(np.ones(6),np.arange(6))==(0.,0.)
    for cut in (x.date.min(),x.date.max()):
        t = parameters(z,cut,x.ticker.unique())
        assert t.trust.eq(0).all() and t.beta5.eq(0).all()
        assert t.a5.eq(1).all()

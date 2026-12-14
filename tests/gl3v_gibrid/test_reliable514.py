import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid.reliable514 import dataset,parameters,adjust


def raw():
    x = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),pd.date_range('2014-06-01',periods=90)],names=['ticker','date']).to_frame(index=False)
    return x.assign(rv=np.random.default_rng(514).lognormal(size=len(x)))


def test_cut():
    a = raw()
    cut = pd.Timestamp('2014-08-03')
    def fit(b):
        x,z = dataset(b)
        g = x[x.date.eq(cut)].assign(h=5)
        return adjust(g,5,parameters(z,cut),sorted(x.ticker.unique()),g.B).set_axis(g.ticker)
    v = fit(a)
    for b in (a[a.date<=cut],a.assign(rv=a.rv.where(a.date<cut,0))):
        pd.testing.assert_frame_equal(v,fit(b))


def test_universe():
    a = raw()
    x,z = dataset(a)
    cut = pd.Timestamp('2014-08-03')
    pars = parameters(z,cut)
    g = x[x.date.eq(cut)].assign(h=5)
    names = sorted(x.ticker.unique())
    out = adjust(g,5,pars,names,g.B)
    pd.testing.assert_frame_equal(out.iloc[:1],adjust(g.iloc[:1],5,pars,names,g.B.iloc[:1]))
    total = (out.control/g.B).sum()
    assert np.isclose((out[63]/g.B).sum()**2,total*pars[2].get((5,g.S.iloc[0]),total))
    x2,_ = dataset(a.drop(index=60))
    assert x2[x2.date.eq(cut)].S.isna().all()


def test_exclude_incomplete_labels():
    x,z = dataset(raw())
    cut = z.loc[z.h.eq(22),'tp'].min()
    assert not any(h==22 for h,s in parameters(z,cut)[2].index)
    x,z = dataset(raw().assign(rv=1.))
    assert x.rho.dropna().eq(1).all()
    assert x.S.dropna().eq(0).all()
    a = z[z.h.eq(22)].iloc[:1]
    assert not len(parameters(a,pd.Timestamp('2015-01-01'))[2])

import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid.krug516_518 import (
    dataset,parameters,adjust,optimum,advantage,weights,stats,PRIOR)


def panel():
    a = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),pd.date_range('2014-06-01',periods=90)],names=['ticker','date']).to_frame(index=False)
    a['rv'] = np.random.default_rng(516).lognormal(size=len(a))
    return a


def test_cut_and_age():
    a = panel()
    cut = a.date.iloc[70]
    def run(b):
        x,z = dataset(b)
        g = x[x.date.eq(cut)]
        pars = parameters(z,cut)
        assert pars==parameters(z.loc[z.tp<cut],cut)
        return adjust(g,22,pars)[0].set_axis(g.ticker)
    before = run(a)
    for b in (a[a.date<=cut],a.assign(rv=a.rv.where(a.date<cut,0))):
        pd.testing.assert_frame_equal(before,run(b),check_exact=True)


def test_missing():
    a = panel()
    a.loc[28,'rv'] = 0.
    x,z = dataset(a)
    assert x.loc[29:50,'B'].isna().all()
    assert z[z.y.eq(0)].D.notna().all()
    assert (z.tp-z.date).dt.days.eq(z.h).all()
    v,w = adjust(x.iloc[[30,120]],1,{})
    assert v.loc[30].isna().all()
    assert v.loc[120].eq(x.loc[120,'B']).all()
    assert w.eq(0).all().all()


def test_numeric():
    a = np.array([1.,2.,.5,1+1e-14,1-1e-14])
    r = np.array([0.,2.,.5,1.,1.])
    d = advantage(a,1.,r)
    assert d[0]==0 and d[1]>0 and d[2]>0
    np.testing.assert_allclose(d, r-r/a-np.log(a),atol=1.e-14)
    assert optimum(np.array([]),np.array([]),np.array([]),.2)==.2
    assert optimum(np.array([1.]),np.array([2.]),np.array([10.]),0.)==0.
    assert optimum(np.array([-.5]),np.array([.5]),np.array([100.]),0.)==1.
    w = optimum(1/a-1,1/a,r,.3)
    assert 0<w<1
    assert abs(((1/a-1)*(r-1/(1-w+w/a))).sum()+22*(w-.3))<1e-12


def test_rare():
    r = np.r_[np.repeat(.5,100),500.]
    d = advantage(.5,1.,r)
    assert (d>0).sum()==100
    v = stats(d,np.ones_like(d),np.full_like(d,2.),r,PRIOR)
    assert weights(v)[:2]==(0.,0.)

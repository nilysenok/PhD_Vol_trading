import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.peers518 import dataset,fit,adjust,residual,root,graphs,partial


def panel():
    x = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),pd.date_range('2014-06-01',periods=122)],names=['ticker','date']).to_frame(index=False)
    x['rv'] = np.random.default_rng(518).lognormal(size=len(x))
    return x


def test_cut():
    a = panel().drop(index=30)
    cut = a.date.iloc[105]
    def run(b):
        data = dataset(b)
        g = data[0].loc[data[0].date.eq(cut)]
        return adjust(g,22,fit(data,cut))[0].set_axis(g.ticker)
    before = run(a)
    for b in (a[a.date<=cut],a.assign(rv=a.rv.where(a.date<cut,0))):
        pd.testing.assert_frame_equal(before,run(b),check_exact=True)


def test_partial():
    x,m,r = np.random.default_rng(3).uniform(size=(3,60))
    a,b,z = residual(x,m,r)
    assert abs((z*r).sum())<1.e-12 and abs((x*z*r).sum())<1.e-12
    g = root(z,r)
    assert abs((z*(1-r*np.exp(-g*z))).sum()+22*g)<1.e-12
    assert root(np.zeros_like(z),r)==0. or abs(root(np.zeros_like(z),r))<1e-14
    assert np.abs(partial(np.column_stack([x,x]),x)).max()<1.e-12


def test_leave_out():
    a = panel()
    cut = a.date[70]
    x,z,w = dataset(a)
    s = graphs(w,cut)['A']
    w.iloc[71,0] = 1000.
    np.testing.assert_array_equal(s,graphs(w,cut)['A'])
    assert x.loc[72,'ix']==71
    x,z,w = dataset(a.drop(index=71))
    assert x.loc[71,'ix']==70
    assert np.isnan(graphs(w,cut)['B'][71]).all()


def test_constant():
    data = dataset(panel().assign(rv=1.))
    x,z,w = data
    m = fit(data,x.date[90])
    assert np.isnan(m[1]['A'][:,1:]).all()
    result,_ = adjust(x[x.date.eq(x.date[90])],1,m)
    assert result.eq(1.).all().all()

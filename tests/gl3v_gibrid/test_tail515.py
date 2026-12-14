import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.tail515 import dataset,parameters,adjust,magnitude


def panel():
    a = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),pd.date_range('2014-06-01',periods=90)],names=['ticker','date']).to_frame(index=False)
    a['rv'] = 1.
    a.loc[[30,35,36,125,190],'rv'] = 20.
    return a


def test_age():
    a = panel()
    x,z = dataset(a)
    assert np.isnan(x.loc[30,'age5']) and x.loc[31,'age5']==0
    assert np.isnan(x.loc[30,'age22'])
    q = parameters(z,x.date[35])
    assert q[1][5][0]==16
    assert q[1][22][0]==0
    assert q[1][5][2]==16
    assert q[0]['c1'][0][5]>0 and q[0]['c2'][0][5]==0
    assert parameters(z,x.date[36])[0]['c2'][0][5]>0
    assert parameters(z.drop(z[(z.tp==x.date[30])&(z.ticker=='Q')].index),x.date[35])[0]['c0'][0][5]>0


def test_future():
    a = panel()
    cut = a.date.iloc[55]
    def run(b):
        x,z = dataset(b)
        g = x[x.date.eq(cut)].assign(age=x.age5)
        return adjust(g,5,parameters(z,cut))[0].set_axis(g.ticker)
    before = run(a)
    pd.testing.assert_frame_equal(before,run(a[a.date<=cut]))
    pd.testing.assert_frame_equal(before,run(a.assign(rv=a.rv.where(a.date<cut,0))))


def test_blocks():
    g = pd.DataFrame(dict(tp=pd.to_datetime(['2014-01-02','2014-01-03','2014-04-04']),r=[5.,7.,8.]))
    m,ms,s = magnitude(g)
    np.testing.assert_allclose([m,ms,s],[8/3,20/7,8/7])


def test_no_tail():
    x,z = dataset(panel().assign(rv=1.))
    g = x[x.date.eq(x.date[70])].assign(age=x.age1)
    v,p = adjust(g,1,parameters(z,x.date[70]))
    np.testing.assert_array_equal(v.to_numpy(),1.)
    for prob,_ in p:
        assert prob.eq(0.).all()

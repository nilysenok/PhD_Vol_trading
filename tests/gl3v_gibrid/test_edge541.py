import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import edge541 as m


def example():
    x = pd.MultiIndex.from_product([range(17),range(7)],names=m.KEY).to_frame(index=False)
    x['broken'] = False
    x['B'] = 1.
    grid = np.ones((len(x),5))
    # Peer close log return +1. Target remains at 1 on each edge.
    grid[x.ticker.ne(0),2:4] = np.e
    grid[1,0] = np.e
    return x,grid


def test_strict_beta_and_common_jump():
    x,b = example()
    v = m.impulses(x,b)
    assert np.isclose(v.X[0],1.)
    assert v.J[1]==1 and v.beta[1]==0
    assert np.isclose(v.beta[2],2/18)
    assert np.isclose(v.other[2],0.)
    b[x.ticker.ne(0),0] = np.e**2
    assert m.impulses(x,b).J[1]==0
    b[0,2] = 100
    assert m.impulses(x,b).X[0]==v.X[0]


def test_missing_donor_or_edge():
    x,b = example()
    b[8,0] = np.nan
    got = m.impulses(x,b)
    assert np.isnan(got.J[1]) and got.beta[2]==0 and got.X[0]>0
    b[0,1:] = np.nan
    assert np.isnan(m.impulses(x,b).X[0])
    x,b = example()
    keep = x.index!=8
    assert np.isnan(m.impulses(x[keep].reset_index(drop=True),b[keep]).J[1])
    x.loc[1,'broken'] = True
    assert np.isnan(m.impulses(x,b).J[1])


def test_truncate_and_perturb():
    x,b = example()
    mask = x.date.lt(4)
    want = m.attach(x,b)[0].query('date==4')
    a = m.impulses(x[mask].reset_index(drop=True),b[mask])
    for i,cols in enumerate(range(0,len(a),4)):
        prev = m.personal(a.iloc[cols:cols+4]).iloc[-1]
        np.testing.assert_allclose(want[prev.index].iloc[i],prev,equal_nan=True)
    b[~mask] = 1000.
    got = m.attach(x,b)[0].query('date==4')
    pd.testing.assert_frame_equal(want,got)


def test_lag_and_empty():
    j = pd.Series([1.,np.nan,1.])
    q = (1+j.fillna(0.).cumsum())/(2+j.notna().cumsum())
    assert m.pattern(j,1,q)[2]==0
    assert m.pattern(j,2,q)[2]>0
    x,b = example()
    b[:,:] = np.nan
    v = m.personal(m.impulses(x,b).iloc[:7])
    assert (v.freq==.5).all() and (v.width==0).all() and v[m.SIGNALS].isna().all(axis=None)


def test_slots_and_root():
    bars = pd.DataFrame(dict(timestamp=pd.to_datetime(['2015-04-15 10:00','2015-04-15 18:10']),
       volume=[1.,1.],open=[1.,1.],close=[1.,1.],high=[1.,1.],low=[1.,1.]))
    assert np.isnan(m.edges(bars,pd.to_datetime(['2015-04-15']))[0,1:]).all()
    z = np.linspace(-1,1,51)
    r = np.exp(.5*z)
    beta = m.flow.coefficient(z,r)
    assert abs((z*(1-r*np.exp(-beta*z))).sum()+22*beta)<1.e-12

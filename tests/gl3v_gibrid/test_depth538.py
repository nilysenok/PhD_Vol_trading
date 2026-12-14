import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import depth538 as m


def example():
    return np.tile([5.,.01,.02,100.],(24,51,1))


def test_history_and_support():
    g = example()
    a = m.measure(g)
    assert np.isnan(a[:11]).all()
    np.testing.assert_allclose(a[11:],np.tile([0.,-1/3,0.,0.],(13,1)))
    g[-1,25:] = np.nan
    assert np.isfinite(m.measure(g)[-1]).all()
    g[-1,11] = np.nan
    assert np.isnan(m.measure(g)[-1]).all()


def test_reversal_and_money():
    g = example()
    g[-1,:,0] = 2.5
    g[-1,:,3] = 100*np.exp(.01*np.arange(51))
    plus = m.measure(g)[-1]
    np.testing.assert_allclose(plus,[-1/3,0,1/9,.5])
    g[-1,:,3] = g[-1,::-1,3].copy()
    np.testing.assert_allclose(m.measure(g)[-1,3],-.5)
    g[:,:,[0,3]] *= 17
    np.testing.assert_allclose(m.measure(g)[-1],plus*[1,1,1,-1],atol=1.e-14)
    g[-1,:,1] = 0
    g[-1,:,3] = 100.
    assert m.measure(g)[-1,3]==0.


def test_asof_missing_and_mutation():
    g = example()
    g[18] = np.nan
    d = pd.date_range('2015-01-01',periods=24)
    q = d[:21]
    y = m.previous(d,m.measure(g),q)
    assert np.isnan(y[19]).all() and np.isfinite(y[20]).all()
    np.testing.assert_array_equal(y,m.previous(d[:20],m.measure(g[:20]),q))
    g[20:] *= 10
    np.testing.assert_array_equal(y,m.previous(d,m.measure(g),q))


def test_grid():
    times = pd.to_datetime(['2015-01-10 '+t for t in ('09:50','10:00','10:10','18:20','18:30')])
    bars = pd.DataFrame(dict(timestamp=times,close=3.,open=3.,high=4.,low=2.,volume=[8,9,0,7,5]))
    grid = m.slots(bars,pd.to_datetime(['2015-01-10']))
    assert grid[0,0,0]==27 and grid[0,-1,0]==21 and np.isnan(grid[0,1:-1]).all()

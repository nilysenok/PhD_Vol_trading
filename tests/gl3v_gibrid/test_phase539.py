import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import phase539 as m


def test_observed_transitions_and_uncertainty():
    a = np.array([0,0,1,1,1,0,1.,np.nan])
    g = np.array([0,1,1,0,0,0,1.,1])
    np.testing.assert_array_equal(m.encode(a,-np.ones(8),g),[5,1,2,3,4,0,1,5])
    wide = np.array([[0,1,0],[1,1,np.nan]])
    np.testing.assert_array_equal(m.classify(wide),[[0,0,0],[np.nan,np.nan,1]])


def test_timing_and_smoothing():
    a = np.arange(600)%3
    transition = m.matrix(a,1)
    assert np.argmax(m.probability(a,1)[0])==2
    for h in m.day.HS:
        v = np.eye(6)
        for _ in range(h+1):
            v = v@transition
        np.testing.assert_allclose(v,m.probability(a,h))
    count = np.zeros((6,6))
    for i,j in zip(a,a[6:]):
        count[i,j] += 1
    np.testing.assert_allclose(m.matrix(a,6),(count+22*(count.sum(0)+1)/(count.sum()+6))
                               /(count.sum(1,keepdims=True)+22))


def test_empty_and_neutral():
    empty = np.array([],int)
    np.testing.assert_allclose(m.probability(empty,22),1/6)
    assert m.severity(empty,empty,1)==(.5,1,1,0)
    assert m.multiplier(.37,.37,.11,1.9)==1.


def test_truncated_history_and_permutation():
    x = pd.MultiIndex.from_product([range(17),pd.date_range('2015-01-01',periods=60)],
                                   names=['ticker','date']).to_frame(index=False)
    grid = np.random.default_rng(539).normal(size=(len(x),4))
    z = m.states(x,grid)
    mask = x.date<x.date[45]
    np.testing.assert_array_equal(m.states(x[mask],grid[mask]),z[mask])
    np.testing.assert_array_equal(m.states(x.assign(ticker=16-x.ticker),grid),z)
    grid[~mask] = np.nan
    altered = m.states(x,grid)
    np.testing.assert_array_equal(z[mask],altered[mask])
    for h in m.day.HS:
        one = mask&x.ticker.eq(3)
        np.testing.assert_array_equal(m.probability(z[one],h),m.probability(altered[one],h))

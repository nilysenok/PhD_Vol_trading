import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug372_374 import peers


@pytest.mark.parametrize('graph',[False,True])
def test_neighbors(graph):
    names = pd.Index(list('ABC'))
    dates = pd.date_range('2018-01-08',periods=3)
    w = np.ones((3,3,3))
    w[0,0,1] = 3
    w[1:] = 0
    net = (names,dates,w) if graph else (names,None,None)
    p = pd.DataFrame(dict(ticker=names,date=dates[1],PF=dates[2]))
    a = p.rename(columns={'PF':'plan'})
    a.loc[2,'plan'] += pd.Timedelta(days=1)
    expected = [[.25,.75,0]] if graph else [[.5,.5,0]]
    np.testing.assert_array_equal(peers(p,a,net)[:1],expected)
    np.testing.assert_array_equal(peers(p[:1],a.iloc[1:],net),expected)
    w[1:]=100
    np.testing.assert_array_equal(peers(p[:1],a,net),expected)
    assert not peers(p[:1],a.assign(date=dates[2]),net).any()
    if graph:
        assert not peers(p.assign(date=dates[0]),a.assign(date=dates[0]),net).any()
        w[:]=0
        assert not peers(p,a,net).any()

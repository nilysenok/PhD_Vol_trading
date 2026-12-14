import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug534_536 as m


def panel():
    x = pd.MultiIndex.from_product([range(17),pd.date_range('2015-01-01',periods=60)],
                                   names=['ticker','date']).to_frame(index=False)
    g = np.random.default_rng(535).normal(size=(len(x),50))
    return x,g


def test_requested_date_does_not_need_any_rows():
    x,g = panel()
    t = x.date[45]
    q = x[x.date==t]
    expected = m.settled(x,g,q)
    assert np.isfinite(expected).all()
    for mask in [x.date<t, (x.date!=t)|(x.ticker<14), x.date<=t]:
        np.testing.assert_array_equal(m.settled(x[mask],g[mask],q),expected)
    g[x.date>=t] = np.nan
    np.testing.assert_array_equal(m.settled(x,g,q),expected)
    twice = pd.concat([q,q])
    np.testing.assert_array_equal(m.settled(x,g,twice),np.vstack([expected]*2))


def test_gap_does_not_select_an_older_group():
    x,g = panel()
    mask = (x.date!=x.date[44])|(x.ticker!=3)
    y = m.settled(x[mask],g[mask],x[:48])
    assert np.isnan(y[:23]).all() and np.isfinite(y[44]).all()
    assert np.isnan(y[45:47]).all() and np.isfinite(y[47]).all()
    with pytest.raises(ValueError):
        m.settled(pd.concat([x,x[:1]]),g,x)


def test_matches_full_grid_and_separates_graph_updates():
    x,g = panel()
    delayed = np.roll(g.reshape(17,60,50),1,axis=1)
    delayed[:,0] = np.nan
    lag = delayed.reshape(-1,50)
    archive = m.clock.match(x.assign(transport=np.abs(lag).mean(1)),lag)
    np.testing.assert_allclose(m.settled(x,g,x),archive,atol=1.e-15)
    # First usable date after loss of support cannot connect to older node.
    g[40] = np.nan
    expected = m.settled(x,g,x)
    assert np.isnan(expected[41:]).any()
    assert np.isfinite(expected[40]).all()

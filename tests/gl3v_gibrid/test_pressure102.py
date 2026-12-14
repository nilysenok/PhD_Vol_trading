import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug102_104 import previous


@pytest.mark.parametrize('n',[102,103,104])
def test_future(n):
    dates = pd.Series(pd.date_range('2014-08-26',periods=402))
    index = pd.Series(1.,index=dates)
    index.iloc[390:395] = 2.
    alt = index.copy()
    alt.iloc[395:] = 10.
    last,a = previous(index,dates,n)
    _,b = previous(alt,dates,n)
    pd.testing.assert_frame_equal(a[:396],b[:396])
    assert last[395]==dates[394]
    assert a.N5[395]==pytest.approx(16.)
    assert np.all(a.N5[:391]==1)
    assert a.N5[396]!=b.N5[396]

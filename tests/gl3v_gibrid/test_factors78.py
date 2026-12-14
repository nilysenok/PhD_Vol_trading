import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug78_80 import source, features, predict, split, frozen


@pytest.mark.parametrize('n',[78,79,80])
def test_no_current_data(n):
    raw = source('2017-02-01')
    keys = raw.loc[raw.date.eq(raw.date.max()),['ticker','date']]
    altered = raw.copy()
    altered.loc[altered.date.eq(raw.date.max()),'rv'] = 9999.
    x = features(raw,keys)
    z = features(altered,keys)
    pd.testing.assert_frame_equal(x,z)
    u,v = split(x)
    assert u.d1.nunique()==1
    assert abs(v.d1.median())<1.e-12
    params = frozen(n)['full']['models']['1']
    g,r,s = predict(x,params)
    assert g.nunique()==1
    np.testing.assert_allclose(s,x.B*g*r)
    np.testing.assert_array_equal(s,predict(z,params)[2])

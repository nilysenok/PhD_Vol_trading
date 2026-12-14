import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug312_314 import shape,center
from models_v2.gl3v.gibrid.round_batch import guard
import pytest


def test_shape():
    d = pd.date_range('2018-01-01 10:00',periods=24,freq='10min')
    e = pd.DataFrame(dict(A=[1.,-1.]*12,B=0.),index=d)
    for n,want in [(312,0.),(313,1/24),(314,.23)]:
        a = shape(e,n)
        assert np.isclose(a.A.item(),want) and np.isnan(a.B.item())
        assert shape(e.iloc[:-1],n).isna().all(axis=None)


def test_past_center():
    a = pd.Series([1.]*21+[np.nan,1.,2.,4.])
    assert center(a).first_valid_index()==23
    assert center(a).loc[23]==1.
    with pytest.raises(ValueError,match='последовательный'):
        guard(312,False)

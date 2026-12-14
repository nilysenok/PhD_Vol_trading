import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid.krug117_119 import weight


@pytest.mark.parametrize('n,signal',[(117,2),(118,1),(119,1)])
def test_joint_pressure(n,signal):
    dates = pd.date_range('2018-01-01',periods=7)
    values = [pd.Series([1.]*5+[v,9.],index=dates) for v in (2,4,1)]
    actual = weight(values,5,n)
    assert actual.iloc[0] == pytest.approx(np.exp(signal/8))
    assert weight([x.iloc[:-1] for x in values],5,n).equals(actual.iloc[:1])
    assert dates[5] not in weight([*values[:2],values[2].drop(dates[5])],5,n)
    assert weight([values[0]*0,*values[1:]],5,n).empty

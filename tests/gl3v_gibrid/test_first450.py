import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug450_452 import risk


@pytest.mark.parametrize('n',[450,451,452])
def test_first(n):
    p = pd.DataFrame(dict(ticker=list('ABCDEFGHIJKLMNOPQ'),
                          date=pd.Timestamp('2019-03-01'),PF=pd.Timestamp('2019-03-02')))
    e = pd.DataFrame(dict(ticker=['A','A','B','B','C','D'],known=pd.to_datetime([
        '2017-03-02','2019-03-02','2017-03-01','2017-03-02','2018-03-02','2019-03-01'])))
    x = risk(p,e,2017,n)
    np.testing.assert_array_equal(x,risk(p,e.drop(index=1),2017,n))
    assert x[3]==0
    expected = {450:2/34,451:1/3,452:(1+1/32)/3}
    assert x[0]==expected[n]
    y = risk(p.assign(PF=pd.Timestamp('2020-01-02')),e,2017,n)
    np.testing.assert_array_equal(y,0.)
    np.testing.assert_array_equal(risk(p,e,2019,n),0.)
    np.testing.assert_array_equal(risk(p.assign(date=pd.Timestamp('2026-01-02'),
                                             PF=pd.Timestamp('2026-01-03')),e,2017,n),0.)

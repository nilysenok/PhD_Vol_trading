import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug447_449 import first,phase,channel


def test_anniversary():
    d = pd.Series(pd.to_datetime(['2016-02-29','2017-03-01','2016-12-31','2017-01-01']))
    np.testing.assert_array_equal(phase(d),[59,60,365,0])


def test_first():
    e = pd.DataFrame(dict(time=[2,1],id=[2,1],isin='s',ref='r',cash=[10,0]))
    assert first(e).cash.tolist()==[0]


@pytest.mark.parametrize('n',[447,448,449])
def test_time(n):
    p = pd.DataFrame(dict(date=pd.to_datetime(['2017-01-01','2018-01-01','2018-01-02']),
                          PF=pd.to_datetime(['2017-01-02','2018-01-02','2018-01-02']),
                          ticker=['a','a','b']))
    e = pd.DataFrame(dict(known=pd.to_datetime(['2017-12-31','2018-01-01']),ticker='a'))
    a = channel(p,e,2017,n)
    np.testing.assert_array_equal(a,channel(p,e.iloc[:1],2017,n))
    m = 5/7/17
    np.testing.assert_allclose(a,{447:[0,m,m],448:[0,5/7,0],449:[0,(5/7+m)/2,m/2]}[n])

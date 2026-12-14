import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug84_86 import composite,market,source


@pytest.mark.parametrize('n,expected',[(84,6),(85,2),(86,10)])
def test_composite(n,expected):
    levels = np.log(pd.DataFrame(dict(d1=[1,1],d5=[3,3],d22=[5,5])))
    x = composite(levels,pd.Series([1.,0.]),n)
    assert x['A'][0]==pytest.approx(expected)
    assert x['G'][0]<x['A'][0]<x['R'][0]
    assert all(v[1]==0 for v in x.values())


def test_upper_history():
    p = source('2016-12-31')
    dates = pd.Series(pd.date_range('2016-04-01','2016-05-01'))
    alt = p.copy()
    alt.loc[alt.date.ge(dates.max()),'rv'] = 1.e8
    q = market(p,dates,True)
    pd.testing.assert_frame_equal(q,market(alt,dates,True))
    assert q.d1.ge(market(p,dates).d1).all()

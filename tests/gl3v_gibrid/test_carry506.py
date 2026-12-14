import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.carry506 import carry
from models_v2.gl3v.gibrid.liquidity505 import signals


def example():
    days = pd.date_range('2015-03-01',periods=3)
    dates = days.repeat(24)+pd.to_timedelta(600+np.tile(np.arange(24)*10,3),unit='m')
    return pd.DataFrame(dict(timestamp=dates,open=1.,close=1.,high=4.,low=.25))


def test_carry():
    b = example()
    b.loc[18,'open'] = .8
    b.loc[24,'open'] = 1.25
    np.testing.assert_allclose(carry(b).iloc[1],[1,1,0])
    b.loc[29,'close'] = 1.25
    b.loc[47,'close'] = 1.5625
    np.testing.assert_allclose(carry(b).iloc[1],[0,1,1])
    b.loc[24,'open'] = 2.
    np.testing.assert_array_equal(carry(b).iloc[1],[0,0,0])


def test_known():
    b = example()
    b.loc[24,'open'] = 1.25
    z = carry(b)
    p = pd.DataFrame(dict(date=z.index,ticker='A'))
    a = signals(p,{'A':z})
    np.testing.assert_array_equal(a[:2],0.)
    b.loc[48,'open'] = .9
    np.testing.assert_array_equal(a,signals(p,{'A':carry(b)}))
    assert len(carry(b.drop(index=23)))==2

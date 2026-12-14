import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.liquidity505 import daily,signals


def example():
    days = pd.date_range('2016-01-01',periods=24)
    dates = days.repeat(24)+pd.to_timedelta(600+np.tile(np.arange(24)*10,24),unit='m')
    return pd.DataFrame(dict(timestamp=dates,open=1.,close=2.,volume=1.,high=2.,low=1.))


def test_history():
    p = example()
    p.loc[528:551,'close'] = 1.
    z = daily(p)
    np.testing.assert_array_equal(z.iloc[:22],np.zeros((22,3)))
    np.testing.assert_allclose(z.iloc[22],[1,0,0])
    q = pd.DataFrame(dict(ticker='X',date=z.index))
    a = signals(q,{'X':z})
    np.testing.assert_array_equal(a[:23],np.zeros((23,3)))
    p.loc[552:,'volume'] = 0.
    np.testing.assert_array_equal(a,signals(q,{'X':daily(p)}))
    assert len(daily(p))==23


def test_adjacent():
    p = example()
    p.loc[528,'volume'] = 50.
    p.loc[529,['high','close']] = 4.
    z = daily(p)
    assert z.iloc[22,1]>0 and z.iloc[22,2]>0
    p.loc[529:551,'timestamp'] += pd.Timedelta(minutes=10)
    assert daily(p).iloc[22,2]==0

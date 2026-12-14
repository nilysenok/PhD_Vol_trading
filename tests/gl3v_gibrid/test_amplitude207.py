import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug207_209 import daily


def test_reversal():
    t = pd.date_range('2018-01-01 10:00',periods=24,freq='10min')
    p = pd.DataFrame(dict(timestamp=t,open=2.,high=4.,low=1.,close=[4.,1.,2.]*8,volume=1.))
    d = daily(p.sample(frac=1,random_state=1))
    np.testing.assert_allclose(d.iloc[0],[1/3,2.5/7,1/3])
    np.testing.assert_allclose(daily(p.assign(close=2.,high=2.,low=2.)).iloc[0],0.)
    assert daily(p.assign(volume=0.)).empty

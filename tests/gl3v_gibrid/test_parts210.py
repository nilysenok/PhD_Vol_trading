import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug210_212 import daily,align


def test_smoothing():
    p = pd.DataFrame([(i,t) for i in range(17) for t in pd.date_range('2018-01-01',periods=3)],
                     columns=['ticker','date']).sample(frac=1,random_state=8)
    p['rv'] = 1.
    p['jump'] = np.nan
    p.loc[p.ticker.eq(0)&p.date.dt.day.eq(2),'jump'] = 10.
    q = p[p.date.dt.day==3].sort_values('ticker')
    d = daily(p)
    for n in (210,211,212):
        x = align(q,d,n)
        np.testing.assert_array_equal(x[1:],0.)
        np.testing.assert_array_equal(x,align(q,daily(p[p.date.dt.day<3]),n))
    np.testing.assert_allclose(align(q,d,210)[0,0],np.log((1-.95/3)/(1-.95/32)))
    np.testing.assert_allclose(align(q,d,211)[0,0],np.log1p(.95/3/(1-.95/32)))

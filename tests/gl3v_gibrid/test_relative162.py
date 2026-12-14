import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug162_164 import daily,align


def test_history():
    p = pd.DataFrame([(i,t) for i in range(17) for t in pd.date_range('2015-01-01',periods=121)],
                     columns=['ticker','date']).sample(frac=1,random_state=5)
    p['rv'] = 1.
    t = p.date.max()
    p.loc[(p.ticker==0)&p.date.isin([t-pd.Timedelta(days=k) for k in [1,2]]),'rv'] = 9.
    q = p[p.date==t].sort_values('ticker')
    a = align(q,daily(p))
    np.testing.assert_allclose(a[0],[5*(2/22-2/88),np.log(8)*(2/22-2/88),10*(1/63-1/88)])
    np.testing.assert_array_equal(a[1:],0.)
    np.testing.assert_array_equal(a,align(q,daily(p[p.date<t])))


def test_no_market():
    p = pd.DataFrame(dict(ticker='X',date=pd.date_range('2016-01-01',periods=50),rv=1.))
    assert daily(p).empty
    assert (align(p,daily(p))==0).all()

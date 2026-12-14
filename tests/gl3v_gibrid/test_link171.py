import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug171_173 import daily,align


def test_individual_deviation():
    p = pd.DataFrame([(i,t) for i in range(17) for t in pd.date_range('2015-01-01',periods=121)],
                     columns=['ticker','date']).sample(frac=1,random_state=5)
    p['rv'] = 1.
    t = p.date.max()
    p.loc[(p.ticker==0)&p.date.ge(t-pd.Timedelta(days=2)),'rv'] = 9.
    q = p[p.date==t].sort_values('ticker')
    full = daily(p)
    prior = daily(p[p.date<t])
    for n in (171,172,173):
        a = align(q,full,n)
        np.testing.assert_allclose(a[0],[4*(1/22-1/88)*(1 if n==172 else 2),0,0])
        np.testing.assert_array_equal(a[1:],0.)
        np.testing.assert_array_equal(a,align(q,prior,n))

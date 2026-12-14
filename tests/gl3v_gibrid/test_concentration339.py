import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug339_341 import scale,features


def test_asof_units_uniform():
    dates = pd.date_range('2015-01-01',periods=60)
    p = pd.MultiIndex.from_product([dates,range(17)],names=['date','ticker']).to_frame(index=False)
    p = p.assign(rv=1.,jump=0.)
    q = p[p.date.eq(dates[50])]
    for n in range(339,342):
        assert np.allclose(features(q,22,scale(p,n))[1],0)
    p.loc[p.ticker.eq(3)&p.date.eq(dates[45]),['rv','jump']] = [8.,5.]
    a = p.copy()
    a.loc[a.ticker.eq(3),['rv','jump']] *= 100
    a.loc[a.date.ge(dates[50]),'rv'] = 9999.
    for n in range(339,342):
        z,x = features(q,22,scale(p,n))
        assert x.any() and z.source_date.eq(dates[49]).all()
        np.testing.assert_allclose(x,features(q,22,scale(a,n))[1])

import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug96_98 import predict,observation,HS


@pytest.mark.parametrize('n',[96,97,98])
def test_no_future(n):
    dates = pd.date_range('2016-01-01',periods=122).repeat(17)
    panel = pd.DataFrame(dict(ticker=np.tile(np.arange(17),122),date=dates,
                              tp=dates+pd.Timedelta(days=5),rv=2.,P=1.))
    t = dates.unique()[90]
    altered = panel.copy()
    altered.loc[altered.tp.ge(t),'rv'] = 1.e-6
    def results(p):
        return predict(p,{h:observation(p) for h in HS},5,n)
    orig,alt = results(panel),results(altered)
    for k,p in orig.items():
        pd.testing.assert_series_equal(p.M[p.date.le(t)],alt[k].M[p.date.le(t)])
        assert p.M.iloc[-1]!=alt[k].M.iloc[-1]
        assert p['count'].iloc[-1]==(63 if n==98 else 116)
        assert p.M.iloc[17*5]==1.
        assert p.M.iloc[17*6]==pytest.approx(1+1/23 if n==97 else 2**(1/23))

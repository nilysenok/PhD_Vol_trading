import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug177_179 import blend


@pytest.mark.parametrize('n',[177,178,179])
def test_maturity(n):
    p = pd.DataFrame(dict(date=pd.date_range('2019-01-01',periods=12),
                          ticker=['A','B']*6,rv=[1.,9.]*6,A=1.,f_harj=9.,H152_P22=3.,C=1.,D=0.,M=1.))
    p = p.assign(tp=p.date+pd.Timedelta(days=1))
    q = p.copy()
    q.loc[q.tp>=q.date.iloc[8],'rv'] = 1.e5
    for (k,w,f),(_,v,g) in zip(blend(p,n),blend(q,n)):
        np.testing.assert_allclose(w[:2],[[.8,.1,.1]]*2)
        np.testing.assert_allclose(w.sum(axis=1),1)
        np.testing.assert_array_equal(f[:9],g[:9])
        np.testing.assert_array_equal(w[:9],v[:9])
        np.testing.assert_allclose(f,w@[3.,1.,9.])
        a = 1/3-1-np.log(1/3)
        if n==179:
            a = np.tanh(a)
        extra = 1 if n==177 else 1+k
        assert np.log(w[2,1]*8/w[2,0])==pytest.approx(a*extra/np.sqrt(k+a*a))

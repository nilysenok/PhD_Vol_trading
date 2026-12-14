import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug174_176 import mixture,GRID


@pytest.mark.parametrize('n',[174,175,176])
def test_three(n):
    p = pd.DataFrame(dict(date=pd.date_range('2019-01-01',periods=12),
                          ticker=['A','B']*6,rv=[1.,9.]*6,A=1.,f_harj=3.,L=9.,C=1.,D=0.,M=1.))
    p = p.assign(tp=p.date+pd.Timedelta(days=1))
    q = p.copy()
    q.loc[q.tp>=q.date.iloc[8],'rv'] = 1.e5
    assert len(np.unique(GRID,axis=0))==15
    for (k,w,f),(_,v,g) in zip(mixture(p,n),mixture(q,n)):
        np.testing.assert_allclose(w[:2],1/3)
        np.testing.assert_allclose(w.sum(axis=1),1)
        np.testing.assert_array_equal(f[:9],g[:9])
        np.testing.assert_array_equal(w[:9],v[:9])
        assert w[10,0]>w[11,0]
        if n==174:
            np.testing.assert_allclose(f,w@[1,3,9])

import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug201_203 import histories,align


@pytest.mark.parametrize('n',[201,202,203])
def test_rank(n):
    t = pd.date_range('2019-01-01',periods=69)
    p = pd.DataFrame(dict(ticker='X',date=t))
    f = {h:pd.DataFrame(dict(ticker='X',date=t-pd.Timedelta(days=h),tp=t,rv=1.,H152_P22=np.exp(-np.arange(69)/100)))
         for h in (1,5,22)}
    f[5] = f[5].drop(index=[67,62])
    d = histories(f)
    x = align(p,d,n)
    np.testing.assert_array_equal(x[0],0.)
    np.testing.assert_allclose(x[-1],{201:[.65,.535,.25],202:[0,0,0],203:[.645,.535,.25]}[n],atol=1.e-14)
    np.testing.assert_array_equal(x,align(p,d.iloc[:-1],n))

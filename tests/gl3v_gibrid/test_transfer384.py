import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug384_386 import transfer


@pytest.mark.parametrize('h',[1,5,22])
def test_direct_transfer(h):
    dates = pd.date_range('2014-06-02',periods=310)
    rng = np.random.default_rng(42)
    a,b = [[pd.DataFrame({'A':rng.normal(size=len(dates))},index=dates)
            for _ in range(3)] for j in range(2)]
    p = pd.DataFrame(dict(ticker='A',date=dates))
    q,x = transfer(p,h,a,b)
    assert not x[:252+h].any() and pd.isna(q.source_date[0])
    for t in (252+h,288):
        z = np.column_stack([v.iloc[t-252-h:t-h,0] for v in a])
        y = np.column_stack([v.iloc[t-252:t,0] for v in b])
        coef = np.linalg.lstsq(np.vstack((z,np.eye(3))),np.vstack((y,np.zeros((3,3)))),rcond=None)[0]
        np.testing.assert_allclose(x[t],np.array([v.iloc[t-1,0] for v in a])@coef,atol=1.e-14)
    assert not np.allclose(x,transfer(p,h,b,a)[1])
    for v in a+b:
        v.iloc[288:]=100
    np.testing.assert_array_equal(x[:289],transfer(p,h,a,b)[1][:289])

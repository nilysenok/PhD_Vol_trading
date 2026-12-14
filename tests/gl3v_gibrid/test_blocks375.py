import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug375_377 import blocks,features


@pytest.mark.parametrize('b',[1,4,16])
def test_blocks(b):
    times = pd.date_range('2015-01-05 10:00',periods=51,freq='10min')
    r = pd.Series((-1.)**(np.arange(51)//b),index=times)
    assert blocks(r)[b].iloc[0]==-1
    assert (blocks(r.abs())==1).all().all()
    assert (blocks(r*0)==0).all().all()
    assert blocks(r.iloc[1:]).empty
    np.testing.assert_allclose(blocks(-3.1*r),blocks(r),atol=1.e-14)
    with pytest.raises(ValueError):
        blocks(pd.concat([r,r]))


def test_history():
    d = pd.date_range('2015-01-01',periods=12)
    p = pd.DataFrame(dict(ticker='X',date=d))
    a = pd.DataFrame(np.ones((3,3)),index=d[:3])
    q,x = features(p,2,{'X':a})
    assert pd.isna(q.source_date.iloc[0]) and q.source_date.iloc[1]==d[0]
    assert not x[:2].any() and not x[10:].any() and (x[2:10]==1).all()
    a.iloc[2]=-1
    np.testing.assert_array_equal(x[:3],features(p,2,{'X':a})[1][:3])

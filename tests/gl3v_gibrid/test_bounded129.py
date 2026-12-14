import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug123_125 import bounded


@pytest.mark.parametrize('count,common,cap',[(17,20,160),(12,1,8),(11,20,8),(17,.5,8)])
def test_market(count,common,cap):
    p = pd.DataFrame(dict(ticker=range(count),tp=pd.Timestamp('2016-01-11'),
                     B=2,y=[2*common]*(count-1)+[1000]))
    out = bounded(p)
    assert out.y.iloc[-1]==2*cap and p.y.iloc[-1]==1000
    assert out.y.iloc[0]==2*min(common,cap)
    with pytest.raises(ValueError):
        bounded(pd.concat([p,p]))

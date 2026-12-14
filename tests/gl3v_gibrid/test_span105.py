import pandas as pd
import pytest
import numpy as np
from models_v2.gl3v.gibrid.krug105_107 import weights


@pytest.mark.parametrize('n,a,b',[(105,0,.5),(106,.5,0),(107,.5,.5)])
def test_sides(n,a,b):
    q = pd.Series(pd.to_datetime(['2016-02-22','2016-02-24','2016-02-25','2016-02-26']))
    w = dict(weights(q,n))
    np.testing.assert_array_equal(w['L1'],[a,1,b,0])
    assert w['L2'][-1]==pytest.approx({105:.25,106:0,107:1/3}[n])
    early = dict(weights(q[:2],n))
    for k in w:
        np.testing.assert_array_equal(w[k][:2],early[k])

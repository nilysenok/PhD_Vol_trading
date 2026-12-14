import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug486_488 import novelty


@pytest.mark.parametrize('n',[486,487,488])
def test_matured(n):
    p = pd.DataFrame(dict(date=[1,2,3,4,5,6,7],tp=[3,4,5,6,7,8,9],ticker=list('AAAAAAB')))
    x = np.array([[0,1,1],[0,2,1],[2,2,1],[1,1,1],[2,1,1],[2,3,1],[1,2,3]],float)
    v = novelty(p,x,n)
    for i,r in p.iterrows():
        a = x[(p.tp<r.date)&(p.ticker==r.ticker)]
        if len(a):
            b = {486:x[i]-a.mean(0),487:x[i]-a[-1],488:np.sign(x[i]-a).sum(0)/(len(a)+1)}[n]
        else:
            b = np.zeros(3)
        np.testing.assert_array_equal(v[i],b)
    ix = [2,0,1,6,5,4,3]
    np.testing.assert_array_equal(novelty(p.iloc[ix],x[ix],n),v[ix])
    x[2:] = 9999
    np.testing.assert_array_equal(novelty(p,x,n)[:2],v[:2])
    x[2:] = [[2,2,1],[1,1,1],[999,999,999],[999,999,999],[999,999,999]]
    np.testing.assert_array_equal(novelty(p,x,n)[:4],v[:4])

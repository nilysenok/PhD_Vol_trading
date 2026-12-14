import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug150_152 import estimates


@pytest.mark.parametrize('n',[150,151,152])
def test_maturity(n):
    p = pd.DataFrame(dict(ticker=list('ABABABAB'),date=[1,1,2,2,3,3,4,4],
            tp=[2,2,3,3,4,4,5,5],rv=[3.,1.]*4,L=1.,M=1.,f_harj=2.,D=0.,state=[1,0,2,1,1,0,3,7]))
    results = dict(estimates(p,n))
    p.loc[p.tp>=3,'rv'] *= 1e5
    for name,q in estimates(p,n):
        cols = ['w','C',f'H{n}_{name}']
        pd.testing.assert_frame_equal(results[name].iloc[:6][cols],q.iloc[:6][cols])
        assert q.w.between(0,1).all() and (q.w.iloc[:4]==0).all()
        assert q.C.gt(0).all() and q.C.iloc[:4].eq(1).all()
        if n!=151:
            assert q.w.iloc[4]>q.w.iloc[5]

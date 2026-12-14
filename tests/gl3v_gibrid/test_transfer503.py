import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.transfer503 import triggers,predict


def test_priors():
    p = pd.DataFrame(dict(ticker=[0,0,0],date=[1,2,3],tp=[2,3,4],H152_P22=1.,rv=[2.,9.,8.]))
    y = predict(p,np.ones((3,3)))
    for k,q in y.items():
        np.testing.assert_allclose(q['H503_'+k],[1.,1.,1+(1+17/18)/18])
        r = predict(p.assign(rv=[2.,1000.,99.]),np.ones((3,3)))[k]
        pd.testing.assert_series_equal(q['H503_'+k],r['H503_'+k])


def test_exclusion():
    d = pd.MultiIndex.from_product([range(3),range(17)],names=['date','ticker']).to_frame(index=False)
    d = d.assign(rv=2.,rsv_neg=(d.ticker<9).astype(float),rv_evening=(d.ticker<9).astype(float),
                 jump=((d.date==1)&(d.ticker==0)).astype(float))
    p = pd.DataFrame(dict(date=[0,1,2,2],ticker=[16,16,16,0]))
    x = triggers(p,d)
    np.testing.assert_array_equal(x,[[0]*3,[0]*3,[1]*3,[0]*3])
    d.loc[d.date>=2,'jump'] = 1.
    np.testing.assert_array_equal(triggers(p,d),x)
    d.loc[d.ticker==8,'rsv_neg'] = 0.
    assert triggers(p,d)[2,2]==0
    with pytest.raises(ValueError):
        triggers(p,d[d.ticker!=8])

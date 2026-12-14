import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug507_509 import profile,kernel,levels,predict


def test_constant():
    y = np.ones((2,252))
    for j in [y,y*.2,y*0]:
        np.testing.assert_allclose(profile(y,j,22),1.)
    with pytest.raises(ValueError):
        profile(y,y*1.1,1)


def test_age():
    a = pd.DataFrame(dict(date=pd.date_range('2014-01-01',periods=255),ticker='A',rv=1.,jump=0.))
    a.loc[251,'jump'] = 1.
    p = a.iloc[251:253].reset_index(drop=True).assign(M=1.,C=1.,D=2.,w=.5,L=1.,f_harj=1.,H152_P22=3.)
    x,ok = levels(p,a,5)
    assert list(ok)==[False,True]
    w = kernel(5)
    assert x[1,2]==pytest.approx(1-w[0]+w[0]**2/(w*w).sum())
    a.loc[252:,'rv'] = 900.
    np.testing.assert_array_equal(x,levels(p,a,5)[0])
    q = predict(p,x,ok,507)
    for k,t in q.items():
        assert t['H507_'+k].iloc[0]==3.
    assert q['P63'].H507_P63.iloc[1]==pytest.approx(2.75+.25*x[1,2])

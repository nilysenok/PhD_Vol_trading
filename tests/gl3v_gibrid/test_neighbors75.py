import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug75_77 import estimate,nearest


def test_ties():
    x = np.array([[0.],[1.],[-1.],[2.]])
    y = np.array([4.,1.,7.,100.])
    assert nearest(x,y,x[:1],2).item()==4.
    assert nearest(x,y,x[:1],8).item()==28.


@pytest.mark.parametrize('n',[75,76,77])
def test_time_and_scaling(n):
    tr = pd.DataFrame(dict(ticker=np.arange(17),tp=pd.Timestamp('2016-12-30'),
                      B=2.,y=6.,d1=0.,d5=0.,d22=0.,logB=np.log(2.)))
    q = tr.assign(date=pd.Timestamp('2017-01-03'),B=4.,y=np.nan)
    np.testing.assert_array_equal(estimate(tr,q,'A',n),12.)
    with pytest.raises(ValueError,match='Заглядывание'):
        estimate(tr,q.assign(date=tr.tp),'A',n)

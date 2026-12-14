import pandas as pd
import pytest
import numpy as np
from models_v2.gl3v.gibrid.krug87_89 import anchor,dividends


def test_anchor():
    date = pd.Timestamp('2016-02-24')
    assert anchor(date,True)[0]==date-pd.Timedelta(days=2)
    assert anchor(date,False)[0]==date-pd.Timedelta(days=1)


@pytest.mark.parametrize('n',[87,88,89])
def test_known(n):
    p = pd.DataFrame(dict(ticker='X',date=pd.date_range('2019-04-04',periods=3),
                          PF=pd.Timestamp('2019-04-09'),Q_fixed=pd.Timestamp('2019-04-09'),V=.001,price=10.))
    ev = pd.DataFrame([dict(ticker='X',known=p.date[1],record=pd.Timestamp('2019-04-10'),
                       stop=p.date[2],agm_known=pd.NaT,dps=1.,status='отменена')])
    other = ev.assign(status='утверждена',agm_known=p.date[2])
    for key,v in dividends(p,n,ev).items():
        assert v[0]==v[2]==0 and v[1]>0
        alt = dividends(p,n,other)[key]
        np.testing.assert_array_equal(v[:2],alt[:2])
        assert alt[2]>0

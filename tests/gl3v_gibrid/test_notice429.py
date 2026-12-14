import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug429_431 import signal


def example():
    return pd.DataFrame(dict(known=pd.to_datetime(['2018-01-01','2018-01-02','2018-01-02',
                                '2018-01-04','2018-01-07']),
        ticker='a',isin='s',ref=['1','1','2','2','3'],amount=[1,1,None,None,1],
        currency='RUB',cash=[1.,0.,0.,0.,1.],cancel=['False','True','False','False','False'],
        record=pd.NaT))


def query(t,h):
    d = pd.to_datetime(t)
    return pd.DataFrame(dict(date=d,PF=d+pd.Timedelta(days=h),ticker='a'))


@pytest.mark.parametrize('n',[429,430,431])
def test_maturity(n):
    p = example()
    q = query(['2018-01-02','2018-01-07'],1)
    x = signal(q,p,n)
    np.testing.assert_array_equal(x[0],0.)
    assert x[1,0]>0
    p.loc[3:,'amount'] = 300.
    np.testing.assert_array_equal(signal(q,p,n)[0],x[0])


def test_survival():
    p = example()
    q = query(['2018-01-07'],2)
    # A at age zero once in three trials. Age one has one repeat in two trials.
    np.testing.assert_allclose(signal(q,p,429),[[0.,0.,.75/3]])
    p.loc[3,'amount'] = 2.
    np.testing.assert_allclose(signal(q,p,429),[[0.,.75/3,0.]])
    p.loc[4,'record'] = q.date.iloc[0]
    np.testing.assert_array_equal(signal(q,p,429),0.)

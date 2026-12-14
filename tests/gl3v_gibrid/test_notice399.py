import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug399_401 import flags


def data():
    days = pd.date_range('2015-03-01',periods=5)
    p = pd.DataFrame(dict(ticker='A',date=days,PF=days+pd.Timedelta(days=1)))
    e = p[['ticker','date']].assign(known=days[0],id='1',plan=days[3])
    a = pd.DataFrame(dict(id=['1','2'],form=['Очная',''],record=[days[3],pd.NaT],
        повест=[1,0],дивиденд=[1,0],выкуп=[0,1],капитал=[0,0],реорганиз=[0,0]))
    return p,e,a


def test_window():
    p,e,a = data()
    np.testing.assert_array_equal(flags(p,e,a,399)[:,0],[0,1,1,1,0])
    np.testing.assert_array_equal(flags(p,e,a,400),np.eye(5,3,k=-1))
    np.testing.assert_array_equal(flags(p,pd.concat([e,e]),a,401).sum(0),[3,3,0])


def test_version():
    p,e,a = data()
    e.loc[2:,'id'] = '2'
    np.testing.assert_array_equal(flags(p,e,a,399).sum(0),[1,0,2])
    np.testing.assert_array_equal(flags(p,e,a,400).sum(0),[1,0,0])
    np.testing.assert_array_equal(flags(p,e,a,401).sum(0),[1,1,2])
    with pytest.raises(ValueError):
        flags(p,e.assign(known=p.date+pd.Timedelta(days=1)),a,399)
    with pytest.raises(ValueError):
        flags(p,e,a.assign(form='x'),399)

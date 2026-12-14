import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug411_413 import levels,inputs


def history():
    p = pd.DataFrame(dict(ticker=list(range(17))+[0,1],rv=[3.]+[1.]*16+[3.,9.],H152_P22=1.,
        tp=pd.to_datetime(['2015-03-02']*17+['2015-03-03','2015-03-04'])))
    return p.assign(date=p.tp-pd.Timedelta(days=1))


def test_history():
    p = history()
    a = levels(p,3,False)
    np.testing.assert_allclose(a[0],[.25,.375,.375])
    b = levels(p,3,True)
    y = 3*np.exp(-.25)
    np.testing.assert_allclose(b[0],[.25,.125+.5*(y-1)/(y+1),.125+.5*(y-1)/(y+1)])
    assert b[1].iloc[2]==.4


def test_cutoff():
    p = history()
    q = pd.DataFrame(dict(ticker=0,date=pd.date_range('2015-03-02',periods=3)))
    a,x = inputs(q,levels(p,3,False))
    np.testing.assert_allclose(x[:,1],[0,.25,.375])
    assert pd.isna(a.source_date.iloc[0])
    p.loc[p.tp.ge('2015-03-04'),'rv'] = 1e5
    np.testing.assert_array_equal(x,inputs(q,levels(p,3,False))[1])


def test_exclude():
    p = history()
    p.loc[:16,'rv'] = np.arange(1.,18.)
    q = pd.DataFrame(dict(ticker=[0],date=pd.to_datetime(['2015-03-03'])))
    a,x = inputs(q,levels(p,3,False))
    m = (.5*8/10+.5*9/11)/2
    np.testing.assert_allclose(x,[[m,-m,-m*m]])

import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid.krug414_416 import scores,levels,inputs


def test_compensate():
    z = np.ones((3,17))
    z[0,0] = 3
    z[1,0] = np.nan
    common = .5/34
    assert scores(z,414)[1,1]==common
    assert scores(z,415)[1,1]==17*common/18
    assert scores(z,415)[2,0]==(.5+17*.5/50)/18
    for n in (414,415):
        assert scores(z,n)[0,0]==.5


def test_time():
    z = np.ones((3,17))
    z[:,0] = 3
    assert scores(z,416)[0,0]==1
    assert scores(z,416)[1,0]==2/(1+np.sqrt(26/18))
    other = z.copy()
    other[1:,1:] = 1e4
    for n in (414,415,416):
        assert scores(z,n)[1,0]==scores(other,n)[1,0]


def test_dates():
    p = pd.DataFrame(dict(ticker=list(range(17))+[1],rv=[3.]+[1.]*17,H152_P22=1.,
        tp=pd.to_datetime(['2015-03-02']*17+['2015-03-03'])))
    p['date'] = p.tp-pd.Timedelta(days=1)
    q = pd.DataFrame(dict(ticker=0,date=pd.date_range('2015-03-02',periods=2)))
    for n in (414,415,416):
        v = levels(p,3,n)
        assert v[0].iloc[0]==v[0].iloc[1]
        a,x = inputs(q,v)
        assert pd.isna(a.source_date.iloc[0])
        assert x[1,1]==(.5 if n==416 else .25)

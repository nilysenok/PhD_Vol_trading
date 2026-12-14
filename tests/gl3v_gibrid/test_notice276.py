import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug276_278 import measures,exposure
from models_v2.gl3v.gibrid.krug279_281 import classify,news


def test_overlap():
    d = pd.Timestamp('2019-01-08')
    p = pd.DataFrame(dict(ticker=['A','B'],date=d,PF=pd.Timestamp('2019-01-14')))
    e = pd.DataFrame(dict(ticker=['A','A','B'],date=d,
                          plan=pd.to_datetime(['2019-01-12','2019-01-13','2019-01-14']),
                          known=pd.to_datetime(['2019-01-01','2019-01-08','2019-01-01'])))
    cash = p.assign(record=pd.to_datetime(['2019-02-13','2019-02-15']))
    z = measures(e,cash)
    np.testing.assert_array_equal(exposure(p,z,276)[:,1],[1,.5])
    np.testing.assert_allclose(exposure(p,z,277)[:,1],[11/30,13/30])
    np.testing.assert_array_equal(exposure(p,z,278)[:,1],[1.,0.])


def test_announcements():
    e = pd.DataFrame(dict(ticker='A',isin='ISIN',ref='1',code='MEET',id=range(5),
                          time=pd.to_datetime(['2019-01-01','2019-01-03','2019-01-03','2019-01-08','2019-02-13']),
                          plan='2019-01-11',status=['plan','cancel','plan','cancel','cancel']))
    e['known'] = e.time+pd.Timedelta(days=1)
    z = classify(e)
    np.testing.assert_array_equal(z.kind,[279,280,281,281])
    p = pd.DataFrame(dict(ticker='A',date=pd.to_datetime(['2019-01-01','2019-01-04','2019-01-05',
                                                          '2019-01-10','2019-01-24'])))
    np.testing.assert_allclose(news(p,z,279),np.log(2)*np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,0]]))
    np.testing.assert_array_equal(news(p,z,281),news(p,z.iloc[:-1],281))

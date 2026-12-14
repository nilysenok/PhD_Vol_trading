import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug81_83 import project,market,source


@pytest.mark.parametrize('day,h,q,length,u',[
    ('2015-03-06',1,'2015-03-09',3,0),
    ('2015-04-30',1,'2015-05-04',4,1),
    ('2016-02-22',1,'2016-02-24',2,1),
    ('2016-02-23',1,'2016-02-24',2,1),
    ('2016-02-17',5,'2016-02-25',1,0)])
def test_projection(day,h,q,length,u):
    p = project(pd.Series([pd.Timestamp(day)]),h)
    assert p.Q.item()==pd.Timestamp(q)
    assert (p.L.item(),p.U.item())==(length,u)


def test_current_and_later_excluded():
    p = source('2016-12-31')
    dates = pd.Series(pd.date_range('2016-04-01','2016-05-01'))
    alt = p.copy()
    alt.loc[alt.date.ge(dates.max()),'rv'] = 1.e8
    pd.testing.assert_frame_equal(market(p,dates),market(alt,dates))

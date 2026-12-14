import pandas as pd
import pytest
from models_v2.gl3v.gibrid.g006_calendar import axis


def test_axis():
    days = pd.date_range('2018-01-05',periods=5)
    a = pd.DataFrame(dict(ticker=['A']*4+['B'],date=days[[0,1,3,4,2]],rv=[1,0,3,4,2]))
    b = axis(a,2)
    assert b.personal[0]==days[3] and b.market[0]==days[2]
    assert b.actual[0]==3 and b.average[0]==1.5
    assert b.total[1]==7 and b.actual[1]==4
    assert axis(a,1).personal[0].weekday()==5
    for z in [a.iloc[:-2],a.assign(rv=[1,0,3,444,2])]:
        x = axis(z,2)
        assert x.personal[0]==days[3] and x.actual[0]==3
    with pytest.raises(ValueError):
        axis(pd.concat([a,a]),2)

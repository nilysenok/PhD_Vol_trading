import pandas as pd
import pytest
import numpy as np
from models_v2.gl3v.gibrid.krug108_110 import daily,multipliers


def bars():
    dates = pd.date_range('2015-03-01 16:00',periods=90)
    t = dates.repeat(20)+pd.to_timedelta(np.tile(np.arange(20)*10,len(dates)),unit='min')
    return pd.DataFrame(dict(begin=t,end=t+pd.Timedelta(minutes=10),close=np.arange(len(t))+1.))


@pytest.mark.parametrize('n',[108,109,110])
def test_no_late(n):
    p = bars()
    a = daily(p)
    assert a.n.eq(14).all()
    q = p.copy()
    cutoff = a.index[74]
    q.loc[(q.end.dt.normalize()>cutoff)|(q.end.dt.hour*60+q.end.dt.minute>=1110),'close'] *= 17
    b = daily(q)
    pd.testing.assert_frame_equal(multipliers(a,n).loc[:cutoff],multipliers(b,n).loc[:cutoff])
    assert daily(p.iloc[:9]).empty
    with pytest.raises(ValueError):
        daily(pd.concat([p,p.head(1)]))

import pandas as pd
import pytest
from signal_close import classify


def test_last_means_last_not_last_good():
    d = pd.date_range('2015-03-01',periods=7)
    t = [d[0] + pd.Timedelta(hours=18),d[1] + pd.Timedelta(hours=10),
         d[3] + pd.Timedelta(hours=18),d[4] + pd.Timedelta(hours=18),
         d[5] + pd.Timedelta(hours=10),d[5] + pd.Timedelta(hours=18)]
    bars = pd.DataFrame(dict(timestamp=t,open=1.,close=[2,2,1,0,3,2]))
    v = classify(d,bars,d)
    assert v.reason.tolist()==['unknown','ok','no_late','no_day','zero','invalid','ok']
    assert v.Z.tolist()==[0,1,0,0,0,0,0]
    assert v.M.tolist()==[1,0,1,1,1,1,0]
    for j in range(len(d)):
        clipped = classify(d[:j],bars[bars.timestamp<d[j]],d[:j+1])
        pd.testing.assert_frame_equal(clipped,v.iloc[:j+1])
        changed = bars.copy()
        changed.loc[changed.timestamp>=d[j],'close'] = 7.
        pd.testing.assert_frame_equal(classify(d,changed,d[:j+1]),clipped)


def test_tie_is_not_missing():
    d = pd.date_range('2015-03-01',periods=2)
    b = pd.DataFrame(dict(timestamp=d[0]+pd.to_timedelta([10,18],unit='h'),open=1.,close=2.))
    with pytest.raises(ArithmeticError,match='unresolved'):
        classify(d,b,d)

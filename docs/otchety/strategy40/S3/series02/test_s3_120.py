import numpy as np
import pandas as pd


def source():
    dates = pd.bdate_range('2019-12-23',periods=18)
    hours = np.repeat((dates.to_numpy().astype('datetime64[D]').astype(int)*24),9)+np.tile(np.arange(10,19),len(dates))
    p = np.full((len(hours),1),100.)
    return dict(o=p,c=p.copy(),h=p.copy(),k=p<0,right=p>0,hours=hours,
                month=np.repeat(dates.to_period('M').asi8,9))


def test_calendar():
    from s3signals import signals
    g = source()
    g['k'][90:] = True
    g['c'][108:] = 101.
    g['c'][109] = 102
    g['h'] = g['c'].copy()
    a = signals(g,120)
    assert a['C'][108] and a['A'][109] and a['B'][117] and a['H'][99]
    g['right'][108] = False
    assert not signals(g,120)['C'].any()


def test_absent():
    from s3signals import signals
    g = source()
    g['k'][90:] = True
    for v in ('o','h','c'):
        g[v][45:90] = np.nan
    assert not signals(g,120)['A'].any()

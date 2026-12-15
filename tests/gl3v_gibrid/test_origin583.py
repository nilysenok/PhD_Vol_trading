import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import origin583 as m


def inputs():
    rng = np.random.default_rng(583)
    dates = pd.date_range('2015-03-01',periods=65)
    day = np.repeat(dates,4)
    bars = pd.DataFrame({'timestamp':day+pd.to_timedelta(np.tile([600,610,620,630],65),unit='min'),
                         'close':np.exp(.001*rng.normal(size=len(day)))})
    return m.audit.rebuild(bars).reset_index().assign(ticker='IRAO'),bars


def test_comparison():
    z = np.zeros((23,4),dtype=np.int64)
    assert not m.shifts(z).any()
    z[:] = 1
    z[0,0] = 4
    z[21] = [2,3,1,0]
    assert m.shifts(z).tolist()==[[True,True,False,False]]*2
    z[0,0] = 5
    assert not m.shifts(z)[0,0]
    z[0,1] = 2**56
    with pytest.raises(ValueError):
        m.shifts(z)


def test_open_and_updates():
    raw,bars = inputs()
    bars.close = np.ones(len(bars))
    bars.loc[bars.index%4==0,'close'] = 1.01
    bars.loc[4*17:,'close'] = 2.
    raw = m.audit.rebuild(bars).reset_index().assign(ticker='IRAO')
    v = m.quantities(raw,bars)
    np.testing.assert_array_equal(m.shifts(v)[0],[True,False,False,False])
    assert v[18,3]==0 and v[1,3]==333333
    assert not v[17,2]
    single = bars.iloc[[0,1,4,8]].copy()
    ends = m.audit.rebuild(single).reset_index()
    assert not m.quantities(ends,single)[:,2:].any()


def test_shift_independence():
    v = np.ones((22,4),dtype=np.int64)
    same = v.copy()
    same[-5:,1:] = 2
    assert m.shifts(v)[0,0]==m.shifts(same)[0,0]
    assert m.shifts(same)[0,1:].all()
    same[-5:,1] = 1
    assert m.shifts(same)[0].tolist()==[False,False,True,True]


def test_cut_and_mutation():
    raw,bars = inputs()
    baseline = m.history(raw,bars)
    assert np.all(baseline[:22,4]==0) and np.all(baseline[22:,4]==1)
    for i in [3,21,22,44,64]:
        s = raw.date.iloc[i]
        prefix = m.history(raw.iloc[:i],bars[bars.timestamp<s])
        np.testing.assert_array_equal(baseline[:i+1],prefix)
        r,b = raw.copy(),bars.copy()
        r.loc[r.date>=s,'rv'] *= 10
        b.loc[b.timestamp>=s,'close'] *= 2
        np.testing.assert_array_equal(m.history(r,b)[:i+1],prefix)
    raw.loc[23,['rv','jump']] = 0.
    z = m.history(raw,bars)
    assert z[23,4]==z[46,4]==1 and not z[24:46,4].any()
    with pytest.raises(ValueError):
        m.history(raw,bars.iloc[::-1])

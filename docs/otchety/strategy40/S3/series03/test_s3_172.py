from nightcheck import check,sample
import numpy as np


def test_future():
    d=sample()
    days = np.arange(len(d['row']))
    d['ordinal'] = days+2*(days//5)
    check(172,d)
    d['ordinal'] = days
    r,m,v = check(172,d)
    for k in 'ABCD':
        np.testing.assert_array_equal(r[k],r['H'])


def test_two_hits():
    d = sample()
    t = np.arange(len(d['row']))
    d['ordinal'] = t+2*(t>=12)
    d['passed'][:] = d['fresh'][:] = True
    d['hh'][:] = np.linspace(.90,.20,17)
    d['c'][:] = d['hour_c'][:] = d['hour_o'][:] = 100
    d['hour_o'][12,0,3:5] = 110
    d['hh'][12:14,3:5] = 1
    d['c'][12,3] = 125
    d['c'][13,3] = 130
    r,m,v = check(172,d)
    assert v['B'][13,4] and not v['B'][13,3]
    assert m['A'][14] and not m['A'][13] and not r['B'][13,4]


def test_dispatch():
    from contextlib import ExitStack
    from types import SimpleNamespace
    import pandas as pd
    import calendar172
    import detail3
    d = sample()
    dates = pd.bdate_range('2018-10-01',periods=len(d['row']))
    f = SimpleNamespace(ds=dates,hh=d['hh'],close=d['c'],on=d['k'],passed=d['passed'],
                        row=d['row'],fresh=d['fresh'])
    g = {k:d[k].repeat(9,0) for k in ('k','month')}
    for k in 'oc':
        g[k] = d['hour_'+k].reshape(-1,17)
    d['ordinal'] = dates.to_numpy(dtype='datetime64[D]').astype(int)
    expected = detail3.twice(172,d)
    with ExitStack() as stack:
        calendar172.setup(stack)
        r,m,i = detail3.dated148.r.rank(172,f,g)
        assert np.array_equal(i,np.flatnonzero(d['row']))
        for idx,group in enumerate((r,m)):
            for key,arr in group.items():
                np.testing.assert_array_equal(arr,expected[idx][key])

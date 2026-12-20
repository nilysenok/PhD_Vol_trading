from checkday3 import tape,verify
import numpy as np
from detail3 import twice


def test_future():
    d = tape()
    d['hour_o'] = d['c'][:,None,:].copy()
    verify(163,d)
    expected = twice(163,d)
    for i in [12,25,66,103,139]:
        short = {k:v[:i+1].copy() for k,v in d.items()}
        short['hour_o'][i] = np.nan
        for names,ref in zip(twice(163,short),expected):
            for k,v in names.items():
                np.testing.assert_array_equal(v,ref[k][:i+1])


def test_transfer():
    d = tape()
    d['fresh'][:] = d['passed'][:] = True
    d['hh'][:] = np.linspace(.90,.20,17)
    d['c'][:] = 100
    d['hh'][12,3] = 1
    d['c'][12,3] = 110
    d['c'][12,2] = 80
    d['hour_o'] = np.full((len(d['row']),9,17),100.)
    d['hour_o'][12,0,2] = 90
    r,m,a = twice(163,d)
    assert r['A'][13,2] and not r['D'][13,2]
    assert r['C'][13,2] and a['banC'][13,2] and not a['B'][13,2]
    d['hour_o'][12,0,2] = np.nan
    assert not twice(163,d)[0]['C'][13,2]


def test_wrapper():
    from contextlib import ExitStack
    from types import SimpleNamespace
    import pandas as pd
    import detail3
    d = tape()
    f = SimpleNamespace(ds=pd.date_range('2018-10-01',periods=len(d['row'])),hh=d['hh'],
        close=d['c'],on=d['k'],passed=d['passed'],row=d['row'],fresh=d['fresh'])
    g = {k:d[v].repeat(9,0) for k,v in zip(('c','o','k','month'),('c','c','k','month'))}
    with ExitStack() as stack:
        detail3.setup(stack)
        r,m,i = detail3.dated148.r.rank(163,f,g)
        assert np.array_equal(i,np.flatnonzero(d['row']))

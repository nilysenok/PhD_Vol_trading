from livecheck3 import market,data,check
from live3 import compare
import numpy as np
import paid173


def test_future():
    d = market()
    for i in (12,20,36,64,102):
        d['hour_div'][i,0,:4] = np.where(np.isfinite(d['hour_o'][i,0,:4]),1.,0.)
    check(173,d)


def example():
    d = market()
    for k in ('hour_c','hour_o','c'):
        d[k][:] = 100
    d['hour_k'][:] = d['k'][:] = d['fresh'][:] = d['passed'][:] = True
    d['hh'][:] = np.linspace(.80,.64,17)
    r = np.zeros_like(d['fresh'])
    r[12:16,:3] = True
    r[16:,1:4] = True
    d['hh'][15:,0] = .76
    e = np.isin(np.arange(len(r)),[12,16])
    return d,(r,e)


def test_current_position():
    d,core = example()
    def owner():
        return compare(173,d,data(d),core,'A',(1,1))
    first = np.where(owner()['fills'][:,0]>0)[0][0]
    d['hour_div'][first//9,first%9,0] = 20
    assert not owner()['team'][16,0]
    d['hour_div'][14,0,0] = 20
    assert owner()['team'][16,0]
    g = data(d)
    g['known'] = np.zeros_like(g['div'])
    recorded = g['div'].copy()
    assert not paid173.signal(173,d,g,core,'A',(1,1))['team'][16,0]
    np.testing.assert_array_equal(g['div'],recorded)


def test_gap_and_peak():
    d,core = example()
    def chosen(k):
        return compare(173,d,data(d),core,k,(1,1))['team'][16,3]
    d['hour_o'][14,0,3] = 102
    d['hour_div'][15,0,3] = 5
    d['hour_o'][15,0,3] = 90
    d['c'][15,3] = 95
    assert chosen('B') and not chosen('E')
    assert chosen('C') and not chosen('F')
    d['fresh'][14,3] = False
    assert chosen('F')
    d['hour_div'][14,0,0] = 1
    assert not chosen('B')


def test_patched_counts(monkeypatch):
    import after172
    seen = []
    def check_counts(*args):
        seen.append(args[-4:])
    monkeypatch.setattr(after172.yscore,'describe',check_counts)
    for n in (173,189):
        after172.describe(None,None,dict.fromkeys('ABC'),None,n,None)
    assert seen==[('173',3296,1232,486),('189',3344,1280,534)]

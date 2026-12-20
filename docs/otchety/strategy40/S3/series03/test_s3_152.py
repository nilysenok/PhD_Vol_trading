from checkday3 import tape,verify
import numpy as np
import trace3


def test_future():
    d = tape()
    r,e = verify(152,d)
    assert np.array_equal(r['E'][13:],r['D'][12:-1])
    counts = trace3.count(d,e,np.arange(d['row'].sum())<60)
    for k in e:
        assert sum(u['events'] for u in counts[k].values())==e[k].sum()-1


def test_handoff():
    d = tape()
    d['fresh'][:] = d['passed'][:] = True
    d['hh'][:] = .8
    d['c'][:] = 100
    for u,(x,y) in enumerate([(0,0),(1,0),(0,1),(2,2),(3,3)],11):
        d['hh'][u,x] = 1
        d['c'][u,y] = 110
    r,m = verify(152,d)
    assert m['B'][14] and m['C'][15] and not m['A'][15]
    assert m['A'][16]
    d['fresh'][12] = False
    r,m = verify(152,d)
    assert not m['C'][15] and not m['B'][14]

import numpy as np
from checkday3 import tape,verify


def test_future_and_vacancy():
    d = tape()
    verify(151,d)
    d['passed'][:] = False
    r,e = verify(151,d)
    assert not any(a.any() for a in r.values())
    assert e['C'].sum()==1


def test_witness():
    d = tape()
    d['passed'][:] = d['fresh'][:] = True
    d['c'][:] = 100
    d['hh'][:] = np.linspace(.92,.10,17)
    d['hh'][12,3] = 1
    d['c'][12,3] = 105
    d['fresh'][12,0] = False
    d['hh'][13,1] = 1
    d['c'][13,1] = 105
    d['passed'][13,1] = False
    r,e = verify(151,d)
    names = lambda k,i:set(np.flatnonzero(r[k][i]))
    assert names('B',13)=={1,2,3} and names('C',13)=={0,1,2} and not e['C'][13]
    assert names('A',13)=={1,2,4} and names('D',13)=={1,3,4}
    assert names('B',14)=={2,3} and names('C',14)=={0,1,2} and e['C'][14]

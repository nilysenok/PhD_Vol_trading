import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    check(336,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(336,d,data(d),(r,m),k,lag)


def spread():
    d=uniform()
    d['c'][21:23,0]=110
    d['c'][21:23,-1]=[90,87]
    return d


def test_extreme():
    d=spread()
    assert ex(d,'A',((23,[0]),))['reasons'][23,0]
    assert ex(d,'B')['reasons'][23,0] and not ex(d,'I')['reasons'][23,0]
    d['c'][22,0]=111
    assert not ex(d,'B')['reasons'][23,0]
    assert not ex(d,'A',((23,[0]),))['reasons'][23,0]
    assert ex(d,'D',((23,[0]),))['reasons'][23,0]


def test_narrow():
    d=spread()
    d['c'][22,1]=102
    d['c'][22,-1]=94
    assert list(ex(d,'C')['reasons'][23,:3])==[1,0,1]
    assert ex(d,'F')['reasons'][23].sum()==3
    d['fresh'][0,8:]=False
    assert not ex(d,'C')['reasons'][23].any()


def test_tie():
    d=spread()
    d['c'][22,1]=110
    assert not ex(d,'J')['reasons'][23,1]
    assert not ex(d,'I')['reasons'][23,0]

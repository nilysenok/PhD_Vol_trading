import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    check(337,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(337,d,data(d),(r,m),k,lag)


def test_two_jumps():
    d=uniform()
    d['c'][63,:2]=105
    d['c'][64,:2]=110
    event=((65,[0,1,2]),)
    for k in 'ADGCFJ':
        assert list(ex(d,k,event)['reasons'][65,:3])==[1,1,0]
    d['c'][63,0]=100
    assert not ex(d,'C',event)['reasons'][65].any()
    assert ex(d,'F',event)['reasons'][65,0]
    d['fresh'][1,0]=False
    assert not ex(d,'F',event)['reasons'][65,0]


def test_top():
    d=uniform()
    d['c'][64,:3]=102
    event=((65,[0,1,2]),)
    assert list(ex(d,'A',event)['reasons'][65,:3])==[1,1,0]
    d['c'][64,:3]=100
    assert not ex(d,'D',event)['reasons'][65].any()


def test_pullback():
    d=uniform()
    d['c'][63,0]=110
    d['c'][64,0]=105
    events=((63,[0]),)
    assert ex(d,'E',events)['reasons'][65,0] and not ex(d,'B',events)['reasons'][65,0]
    d['c'][64,1]=102
    assert ex(d,'B',events)['reasons'][65,0]

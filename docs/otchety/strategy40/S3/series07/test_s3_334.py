import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    check(334,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(334,d,data(d),(r,m),k,lag)


def test_two_means():
    from rules334 import shape
    from peer334 import shift
    rng=np.random.default_rng(42)
    for x in rng.integers(-2,3,(500,9)):
        assert shift(x.tolist())==shape(x)
    assert shape(np.zeros(9,dtype=int))==(False,False,False)
    assert shape(np.array([1]*6+[-1]*3))==(True,True,False)
    assert shape(np.array([0]*6+[-12,2,2]))==(True,False,True)


def test_pullback():
    d=uniform()
    d['hour_c'][14,6:,0]=99
    events=((12,[0]),)
    assert ex(d,'A',events)['reasons'][15,0]
    assert ex(d,'B',events)['reasons'][15,0]
    d['hour_c'][12,8,0]=101
    assert not ex(d,'A',events)['reasons'][15,0]
    d['hour_c'][13,1,0]=np.nan
    assert not ex(d,'B',events)['reasons'][15,0]


def test_common():
    d=uniform()
    d['hour_c'][11,6:,:9]=99
    for k in 'CFJ':
        assert ex(d,k)['reasons'][12].sum()==3
    d['hour_c'][10,1,8]=np.nan
    assert not ex(d,'C')['reasons'][12].any()
    d['hour_o'][11,8,9:]=np.nan
    assert not ex(d,'C')['reasons'][12].any()

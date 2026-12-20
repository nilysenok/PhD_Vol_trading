import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    check(347,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(347,d,data(d),(r,m),k,lag)


def test_price():
    d=uniform()
    d['c'][30,0]=99.9
    for k in 'DG':
        assert ex(d,k)['reasons'][31,0]
    assert not ex(d,'A')['reasons'][31,0]
    d['c'][30,0]=99.
    assert ex(d,'A')['reasons'][31,0]
    d['hour_c'][11:22,0,0]=np.nan
    d['hour_o'][11:22,0,0]=np.nan
    assert not ex(d,'A')['reasons'][31,0]


def test_return():
    d=uniform()
    d['hour_k'][24,3:8,0]=False
    assert ex(d,'B')['reasons'][25,0]
    assert not ex(d,'E')['reasons'][25,0]
    e=((12,[0]),(25,[]),(26,[0]))
    assert not ex(d,'B',e)['reasons'][26,0]


def test_third():
    d=uniform()
    d['c'][31,3]=100.05
    e=((12,[0,1,2]),(32,[0,1,3]))
    assert ex(d,'C',e)['reasons'][32,3]
    assert not ex(d,'F',e)['reasons'][32,3]
    assert ex(d,'J',e)['fills'][32*9,2]==-1


def test_count():
    from stage347 import a,core,patch,method
    with core.context(),patch.object(a,'method',method):
        assert a.count(347)==1363
        assert 'A_main_signal_to_reentry' in a.manifest(345,'01')['previews']

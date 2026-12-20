import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    check(349,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(349,d,data(d),(r,m),k,lag)


def test_catchup():
    d=uniform()
    e=((22,[15]),)
    d['c'][21,15]=101
    d['c'][16,5:12]=110
    assert ex(d,'A',e)['reasons'][22,15]
    d['c'][21,6:11]=104
    assert not ex(d,'A',e)['reasons'][22,15]
    assert ex(d,'D',e)['reasons'][22,15]
    d['fresh'][18,8]=False
    assert not ex(d,'G',e)['reasons'][22,15]


def test_waves():
    d=uniform()
    d['c'][11,:5]=105.
    d['c'][16,12:16]=120.
    assert not ex(d,'B')['reasons'][17,0]
    assert ex(d,'E')['reasons'][17,0]
    assert ex(d,'I')['reasons'][17,0]
    d['c'][16,13:16]=100.
    assert ex(d,'B')['reasons'][17,0]
    assert not ex(d,'B',((13,[0]),))['reasons'][17,0]


def test_end():
    d=uniform()
    d['c'][11,:5]=101
    assert not ex(d,'C')['reasons'][17,0]
    assert ex(d,'F')['reasons'][17,0]
    d['c'][16,5:10]=102
    assert ex(d,'C')['reasons'][17,0]
    d['c'][16,12:15]=102
    assert not ex(d,'J')['reasons'][17,0]


def test_count():
    from stage347 import a,core,patch,method
    with core.context(),patch.object(a,'method',method):
        assert a.count(349)==1417
        assert 'A_main_signal_to_reentry' in a.manifest(345,'01')['previews']

import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    check(348,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(348,d,data(d),(r,m),k,lag)


def draw():
    d=uniform()
    d['c'][19:26]=92
    d['c'][19,16]=90
    return d


def test_common():
    d=draw()
    d['c'][24,:8]=100
    d['c'][25,8]=100
    e=((26,[0,8,9]),)
    assert list(ex(d,'A',e)['reasons'][26,[0,8,9]])==[0,1,0]
    assert ex(d,'G',e)['reasons'][26].sum()==3
    d['fresh'][6,:9]=False
    assert not ex(d,'A',e)['reasons'][26].any()


def test_sole():
    d=draw()
    d['c'][22:26,0]=110
    e=((26,[0,2]),)
    assert not ex(d,'B',e)['reasons'][26,0]
    assert ex(d,'I',e)['reasons'][26,0]
    d['c'][22,3]=100
    assert ex(d,'B',e)['reasons'][26,0]
    assert not ex(d,'E',e)['reasons'][26,0]


def test_owned():
    d=draw()
    assert ex(d,'J')['reasons'][26,0]
    assert not ex(d,'C')['reasons'][26,0]
    d['c'][25,3:13]=100
    assert ex(d,'C')['reasons'][26].sum()==1
    assert ex(d,'F')['reasons'][26].sum()==3


def test_count():
    from stage347 import a,core,patch,method
    with core.context(),patch.object(a,'method',method):
        assert a.count(348)==1390
        assert 'A_main_signal_to_reentry' in a.manifest(345,'01')['previews']

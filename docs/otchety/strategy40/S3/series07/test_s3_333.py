import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    x=sample()
    d={k:np.concatenate((v,v,v)) for k,v in x.items()}
    d["row"][12:]=True
    d["fresh"][:]=True
    check(333,d,keys="ABCDEFGIJ",cuts=(12,254,390))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(333,d,data(d),(r,m),k,lag)


def extended():
    d=uniform()
    return {k:np.concatenate([v,v]) for k,v in d.items()}


def test_turn():
    from rules333 import flags
    d=extended()
    d['c'][:3]=90
    d['c'][254,1:]=99
    d['k'][253,0]=False
    assert flags(d,255,0)=={'A'}
    d['c'][253,1:]=99
    assert 'G' in flags(d,255,0)
    d['fresh'][254,8:]=False
    assert not flags(d,255,0)


def test_break():
    d=extended()
    d['c'][:3]=120
    d['c'][254,0]=101
    events=((255,[0]),)
    assert ex(d,'B',events)['reasons'][255,0]
    assert not ex(d,'E',events)['reasons'][255,0]
    d['c'][254,1:]=102
    assert not ex(d,'B',events)['reasons'][255,0] and ex(d,'I',events)['reasons'][255,0]


def test_twice():
    d=extended()
    d['c'][:3,1:]=90
    d['c'][253:255,1:]=99
    events=((255,[0]),)
    assert ex(d,'C',events)['reasons'][255,0]
    d['c'][252,1:]=99
    assert not ex(d,'C',events)['reasons'][255,0]
    assert ex(d,'J',events)['reasons'][255,0]
    d['c'][254,0]=101
    assert not ex(d,'J',events)['reasons'][255,0]

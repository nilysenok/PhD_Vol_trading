import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    x=sample()
    d={k:np.concatenate((v,v,v)) for k,v in x.items()}
    d["row"][12:]=True
    d["fresh"][:]=True
    check(340,d,keys="ABCDEFGIJ",cuts=(12,254,390))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(340,d,data(d),(r,m),k,lag)


def extended():
    d=uniform()
    return {k:np.concatenate([v,v]) for k,v in d.items()}


def test_correction():
    d=extended()
    d['c'][:2,1:]=70.
    d['c'][252,1:]=110.
    d['c'][253,1:]=90.
    d['c'][253,0]=101.
    d['hour_c'][253,4:]=90.
    events=((252,[0]),)
    for k in 'ADGCFJ':
        assert ex(d,k,events)['reasons'][254,0]
    d['fresh'][0,8:]=False
    assert not ex(d,'A',events)['reasons'][254,0]


def test_recovery():
    d=extended()
    d['c'][:2,1:]=130.
    d['c'][252,1:]=90.
    d['c'][253,1:]=110.
    event=((254,[0]),)
    assert ex(d,'B',event)['reasons'][254,0]
    assert not ex(d,'E',event)['reasons'][254,0]
    d['hour_c'][253,5:,0]=110.
    assert not ex(d,'B',event)['reasons'][254,0]
    d['hour_o'][253,8,0]=np.nan
    assert not ex(d,'B',event)['reasons'][254,0]


def test_halves():
    from rules340 import flags
    from peer340 import possible
    rng=np.random.default_rng(42)
    d=extended()
    for _ in range(30):
        d['c'][:254]=rng.uniform(90,110,(254,17))
        d['hour_c'][253]=rng.uniform(90,110,(9,17))
        assert flags(d,254,0)=={k for k in 'ABCDEFGIJ' if possible(d,253,0,k)}

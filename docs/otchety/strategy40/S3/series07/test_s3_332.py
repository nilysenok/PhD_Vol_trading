import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    x=sample()
    d={k:np.concatenate((v,v,v)) for k,v in x.items()}
    d["row"][12:]=True
    d["fresh"][:]=True
    check(332,d,keys="ABCDEFGIJ",cuts=(12,254,390))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(332,d,data(d),(r,m),k,lag)


def extended():
    d=uniform()
    return {k:np.concatenate([v,v]) for k,v in d.items()}


def test_jump():
    d=extended()
    d['c'][1:254,0]=100.
    d['c'][253,0]=111.
    events=((254,[0]),)
    for k in 'ACDFGIJ':
        assert ex(d,k,events)['reasons'][254,0]
    assert not ex(d,'B',events)['reasons'][254,0]
    d['fresh'][1,0]=False
    assert not ex(d,'C',events)['reasons'][254,0]


def test_pause():
    d=extended()
    d['c'][190:232,1]=110.
    d['c'][232:253,1]=105.
    d['c'][253,1]=108.
    events=((254,[1]),)
    assert ex(d,'B',events)['reasons'][254,1]
    assert ex(d,'E',events)['reasons'][254,1]
    d['c'][252,1]=108.
    assert not ex(d,'B',events)['reasons'][254,1]


def test_erasure():
    from rules332 import choices
    from peer332 import exclude
    prices=np.ones(253)*100.
    prices[-2:]=[105,110]
    assert 'J' in choices(prices) and 'C' not in choices(prices)
    rng=np.random.default_rng(42)
    for _ in range(50):
        prices=rng.uniform(80,100,253)
        assert choices(prices)=={k for k in 'ABCDEFGIJ' if exclude(prices,k)}

import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    x=sample()
    d={k:np.concatenate((v,v,v)) for k,v in x.items()}
    d["row"][12:]=True
    d["fresh"][:]=True
    check(339,d,keys="ABCDEFGIJ",cuts=(12,254,390))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(339,d,data(d),(r,m),k,lag)


def extended():
    d=uniform()
    return {k:np.concatenate([v,v]) for k,v in d.items()}


def test_segments():
    import rules339,peer339
    z=np.full(253,100.)
    m=-np.ones(63)
    assert rules339.flags(z,m)==set('ADGI')
    z[189]=110
    z[-1]=90
    assert rules339.flags(z,m)==set('BEIGCJ')
    m[:-3]=0
    assert not rules339.flags(z,m)
    m[-4]=-1
    assert rules339.flags(z,m)==set('CJ')
    rng=np.random.default_rng(42)
    for _ in range(50):
        z=rng.uniform(80,100,253)
        m=rng.normal(size=63)
        assert rules339.flags(z,m)=={k for k in 'ABCDEFGIJ' if peer339.block(z,m,k)}


def test_gaps():
    d=extended()
    d['c'][190:254,1:]=np.arange(100,36,-1)[:,None]
    event=((254,[0]),)
    assert ex(d,'A',event)['reasons'][254,0]
    d['fresh'][1,0]=False
    assert not ex(d,'A',event)['reasons'][254,0]
    d['fresh'][1,:]=True
    d['fresh'][190,9:]=False
    assert ex(d,'A',event)['reasons'][254,0]
    d['fresh'][190,8]=False
    assert not ex(d,'A',event)['reasons'][254,0]


def test_owner():
    d=extended()
    d['c'][190:254,1:]=np.arange(100,36,-1)[:,None]
    event=((252,[0]),)
    d['c'][253,0]=90.
    assert ex(d,'C',event)['reasons'][254,0]
    d['c'][253,0]=100.
    assert not ex(d,'C',event)['reasons'][254,0]

import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    check(330,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(330,d,data(d),(r,m),k,lag)


def history():
    d=uniform()
    rng=np.random.default_rng(42)
    noise=rng.choice([-1.,1.],size=(26,17))*.001
    factor=np.where(np.arange(26)%2==0,-1.,1.)*(.02+np.arange(26)*.0001)
    noise[:,2]=noise[:,0]-.002
    noise[:,1]+=.004
    d['c'][1:132:5]=100*np.vstack([np.ones(17),np.cumprod(1+factor[:,None]+noise,axis=0)])
    return d


def test_strong():
    d=history()
    events=((120,[0,1]),(132,[0,1,2]))
    for k in 'ABGI':
        assert ex(d,k,events)['reasons'][132,2]
    d['fresh'][1,0]=False
    assert not ex(d,'A',events)['reasons'][132,2]
    assert not ex(uniform(),'G',events)['reasons'][132,2]


def test_pairs():
    import peer330,rules330
    rng=np.random.default_rng(123)
    d=uniform()
    seen=set()
    for _ in range(40):
        d['c'][:]=rng.uniform(95,105,d['c'].shape)
        keys=rules330.choices(d,132,2,np.array([0,1]))
        assert keys=={k for k in rules330.LIVE if peer330.check_one(d,132,2,{0,1},k)}
        seen.update(keys)
    assert seen==set(rules330.LIVE)


def test_group_size():
    d=history()
    d['fresh'][1,8:]=False
    events=((120,[0]),(132,[0,2]))
    for k in 'AGCJ':
        assert not ex(d,k,events)['reasons'][132,2]

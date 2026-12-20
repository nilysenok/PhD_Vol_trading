import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    check(342,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(342,d,data(d),(r,m),k,lag)


def test_shared():
    from test_s3_330 import history
    d=history()
    events=((120,[0,1]),(132,[0,1,2]))
    assert ex(d,'G',events)['reasons'][132,2]
    d['fresh'][130,2]=False
    assert not ex(d,'G',events)['reasons'][132,2]


def test_pairs():
    import peer342,rules342
    rng=np.random.default_rng(42)
    d=uniform()
    seen=set()
    for _ in range(90):
        d['c'][:]=rng.uniform(95,105,d['c'].shape)
        a={k for k in rules342.LIVE if rules342.check_rule(d,132,k,2,np.array([0,1]))}
        b={k for k in peer342.LIVE if peer342.test_one(d,132,k,2,{0,1})}
        assert a==b
        seen.update(a)
    assert set('ADGBEIFJ')<=seen


def test_ties():
    from test_s3_330 import history
    from rules342 import check_rule
    d=history()
    assert not check_rule(d,132,'A',2,np.array([],dtype=int))
    assert not check_rule(uniform(),132,'D',2,np.array([0]))
    d['c'][130]=d['c'][131]
    for k in 'BEICFJ':
        assert not check_rule(d,132,k,2,np.array([0,1]))

import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    check(331,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(331,d,data(d),(r,m),k,lag)


def path():
    d=uniform()
    changes=np.tile(np.where(np.arange(63)%2==0,-.01,.01)[:,None],(1,17))
    changes[:,0]=np.r_[np.repeat(.002,30),np.repeat(-.003,33)]
    changes[:,1]=np.where(changes[:,1]<0,.001,-.003)
    d['c'][1:65]=100*np.vstack([np.ones(17),np.cumprod(1+changes,axis=0)])
    return d


def test_signs():
    d=path()
    events=((65,[0,1,2]),)
    assert list(ex(d,'A',events)['reasons'][65,:3])==[1,0,1]
    assert ex(d,'B',events)['reasons'][65,1]
    assert ex(d,'I',events)['reasons'][65,1]
    assert ex(d,'G',events)['reasons'][65,2]
    d['fresh'][1,8:]=False
    assert not ex(d,'A',events)['reasons'][65].any()


def test_exclusion():
    d=path()
    previous=ex(d,'C',((50,[0]),))
    assert list(previous['reasons'][64:66,0])==[1,0]
    events=((64,[0]),)
    assert ex(d,'C',events)['reasons'][65,0]
    d['hh'][64,3]=1
    assert not ex(d,'C',events)['reasons'][65,0]
    assert not ex(uniform(),'G',events)['reasons'].any()


def test_one_gain():
    from rules331 import flags
    from peer331 import exclude
    m=np.r_[np.full(25,-.01),np.full(38,.01)]
    x=np.r_[np.full(13,.002),np.full(12,-.001),np.full(38,.003)]
    assert 'A' not in flags(x,m) and 'C' in flags(x,m)
    for k in 'ABCDEFGIJ':
        assert exclude(k,x,m)==(k in flags(x,m))

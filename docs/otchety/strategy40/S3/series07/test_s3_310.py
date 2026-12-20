import numpy as np
import flow7
from livecheck3 import market,data
from driver7 import check,compare


def sample():
    d=market()
    d['fx']=np.tile([1,1,.01,1,-1.],(len(d['row']),1))
    return d


def test_future():
    d=sample()
    d['fx'][::3] = [1,-1,-.01,1,1]
    check(310,d,keys="ABCDEFGIJ",cuts=(12,28,63))


def uniform():
    d=sample()
    d['hour_k'][:] = d['k'][:] = d['fresh'][:] = d['passed'][:] = True
    d['hour_o'][:] = d['hour_c'][:] = d['c'][:] = 100
    d['hh'][:] = np.linspace(.90,.20,17)
    return d


def example(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d['k']),np.zeros(len(d['row']),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(310,d,data(d),(r,m),k,lag)


def test_first():
    d=uniform()
    d['c'][11,:]=102
    d['c'][11,2]=103
    assert list(example(d,'A')['reasons'][12,:3])==[1,1,0]
    d['fx'][12]=0
    assert not example(d,'A')['reasons'][12].any()
    assert example(d,'D')['reasons'][12].sum()==2
    d['c'][15,:]=102
    d['hour_k'][14,:,0]=False
    assert example(d,'A')['reasons'][16,0]==0
    assert example(d,'A',((12,[0]),(15,[1]),(16,[0])))['reasons'][16,0]==1


def test_open():
    d=uniform()
    d['c'][11,:]=99
    d['c'][11,:3]=101
    d['hour_o'][11,0,:3]=[101,100,np.nan]
    assert list(example(d,'B')['reasons'][12,:3])==[1,0,0]
    assert list(example(d,'I')['reasons'][12,:3])==[1,1,0]


def test_decline():
    d=uniform()
    d['c'][13,1:]=102
    d['fx'][14]=[1,-1,-.03,1,1]
    r=example(d,'C')
    assert list(r['reasons'][14,:3])==[1,0,0]
    assert r['team'][15,0]
    d['fx'][14,3]=0
    assert not example(d,'C')['reasons'][14].any()

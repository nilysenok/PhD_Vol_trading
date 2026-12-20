import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fx"][::3]=[1,-1,-.01,1,1]
    d["fx"][1::4]=0
    check(312,d,keys="ABCDEFGIJ",cuts=(12,63,137))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(312,d,data(d),(r,m),k,lag)


def test_return():
    d=uniform()
    d['hour_o'][11,0,:3]=[101,101,np.nan]
    d['c'][11,1]=100.1
    assert list(ex(d,'A')['reasons'][12,:3])==[1,0,0]
    assert list(ex(d,'G')['reasons'][12,:3])==[1,1,0]
    d['fx'][12]=0
    assert not ex(d,'A')['reasons'][12].any()
    assert ex(d,'D')['reasons'][12,0]==1


def test_recovery():
    d=uniform()
    d['hour_o'][13,0,:3]=99
    d['c'][13,1]=99.5
    d['fx'][14]=[1,-1,-.01,1,1]
    assert list(ex(d,'B')['reasons'][14,:3])==[0,1,0]
    d['fx'][14]=[1,0,0.,1,1]
    assert ex(d,'B')['reasons'][14].sum()==3
    d['fx'][14]=0
    assert not ex(d,'B')['reasons'][14].any()


def test_repeat():
    d=uniform()
    d['hour_o'][14:16,0,0]=101
    d['hour_k'][14,:,0]=False
    d['hour_k'][15,:,0]=False
    assert ex(d,'C')['reasons'][16,0]==1
    assert not ex(d,'C',((12,[0]),(14,[]),(16,[0])))['reasons'][16,0]
    d['fx'][15]=0
    assert ex(d,'F')['reasons'][16,0] and not ex(d,'C')['reasons'][16,0]

import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fx"][::3]=[1,-1,-.01,1,1]
    d["fx"][1::4]=0
    check(313,d,keys="ABCDEFGIJ",cuts=(12,63,137))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(313,d,data(d),(r,m),k,lag)


def test_catchup():
    d=uniform()
    d['c'][13,0]=101
    d['c'][14,:]=d['c'][13,:]*1.01
    assert list(ex(d,'A')['reasons'][15,:3])==[1,0,0]
    d['fx'][14]=0
    assert not ex(d,'A')['reasons'][15].any()
    assert ex(d,'D')['reasons'][15,0]==1


def test_late():
    d=uniform()
    d['c'][10:12,:]=101
    d['c'][10,:2]=100
    d['c'][11,:]=103
    d['fx'][12]=[1,-1,-.01,1,1]
    assert list(ex(d,'B')['reasons'][12,:3])==[1,1,0]
    d['fresh'][10,:9]=False
    assert not ex(d,'B')['reasons'][12].any()


def test_former():
    d=uniform()
    d['c'][13,0]=103
    d['c'][13,2]=99
    d['c'][14,0]=101
    d['c'][14,2]=98
    d['fx'][15]=[1,-1,-.01,1,1]
    assert list(ex(d,'C')['reasons'][15,:3])==[0,0,1]
    d['hh'][13,1]=.99
    assert not ex(d,'C')['reasons'][15].any()
    assert ex(d,'J')['reasons'][15,2]

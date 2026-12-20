import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fx"][::3]=[1,-1,-.01,1,1]
    d["fx"][1::4]=0
    check(311,d,keys="ABCDEFGIJ",cuts=(12,63,137))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(311,d,data(d),(r,m),k,lag)


def priced():
    d=uniform()
    for i in range(12,len(d['row'])):
        z=.01 if i%2 else -.01
        d['fx'][i]=[1,np.sign(z),z,1,-np.sign(z)]
        r=np.full(17,z)
        r[0]=z if i<75 else -z
        d['c'][i-1]=d['c'][i-2]*np.exp(r)
    return d


def test_slope():
    d=priced()
    rights=((43,(1,)),)
    assert ex(d,'A',rights)['reasons'][43,1]==0
    assert ex(d,'A',((45,(1,)),))['reasons'][45,1]==1
    d['fx'][45]=0
    assert ex(d,'A',((45,(1,)),))['reasons'][45,1]==0
    assert ex(d,'D',((45,(1,)),))['reasons'][45,1]==1


def test_shift():
    d=priced()
    assert ex(d,'C')['reasons'][137,0]==1
    d['fx'][:,2]=0
    assert not ex(d,'C')['reasons'].any()


def test_hold():
    d=priced()
    d['c'][59,2]=d['c'][58,2]*np.exp(-.002)
    assert ex(d,'B')['reasons'][60,2]==0
    assert ex(d,'I')['reasons'][60,2]==1

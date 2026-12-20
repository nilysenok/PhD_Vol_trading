import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fx"][::3]=[1,-1,-.01,1,1]
    d["fx"][1::4]=0
    rng=np.random.default_rng(42)
    offset=rng.integers(0,10,len(d["row"]))
    d["index_notice"]=np.zeros((len(offset),11),int)
    t=np.arange(len(offset))
    d["index_notice"][:,0]=offset!=0
    d["index_notice"][:,1:3]=rng.integers(0,4,(len(offset),2))
    d["index_notice"][:,6:8]=np.column_stack([1+(t//16)%12,1+t%27])
    d["index_notice"][::13]=0
    check(324,d,keys="ABCDEFGIJ",cuts=(12,63,137))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(324,d,data(d),(r,m),k,lag)


def market():
    d=uniform()
    d['index_notice']=np.zeros((len(d['row']),11),int)
    return d


def setday(d,i,a=1,b=1,month=3,day=10):
    d['index_notice'][i,:8]=[1,a,b,a+b,2,16,month,day]


def test_empty():
    d=market()
    d['c'][11,0]=99
    setday(d,12,0,0)
    assert not ex(d,'A')['reasons'][12].any()
    assert ex(d,'D')['reasons'][12,0] and ex(d,'G')['reasons'][12,0]
    setday(d,12,1,1,2,28)
    assert not ex(d,'D')['reasons'][12].any()
    assert ex(d,'A')['reasons'][12,0]


def test_breadth():
    d=market()
    d['c'][13,:9]=99
    d['c'][13,0]=97
    setday(d,14,0,1)
    assert list(ex(d,'B')['reasons'][14,:3])==[1,0,0]
    d['c'][13,8]=100
    assert not ex(d,'B')['reasons'][14].any()
    d['fresh'][13,8:]=False
    assert not ex(d,'C')['reasons'][14].any()


def test_overtake():
    d=market()
    d['c'][13]=98
    d['c'][13,0]=99
    setday(d,14,2,1)
    assert list(ex(d,'C')['reasons'][14,:3])==[0,1,1]
    assert list(ex(d,'J')['reasons'][14,:3])==[1,1,1]
    setday(d,14,1,1)
    assert ex(d,'C')['reasons'][14,0]

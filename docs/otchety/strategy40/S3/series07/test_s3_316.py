import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fx"][::3]=[1,-1,-.01,1,1]
    d["fx"][1::4]=0
    rng=np.random.default_rng(42)
    d["metals"]=rng.choice([-1.,0.,1.],size=(len(d["row"]),18))
    d["metals"][:,0]=1
    d["metals"][::7]=0
    check(316,d,keys="ABCDEFGIJ",cuts=(12,63,137))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(316,d,data(d),(r,m),k,lag)


def market():
    d=uniform()
    d['metals']=np.zeros((len(d['row']),18))
    return d


def setday(d,t,usd,raw,cross):
    line = d['metals'][t]
    line[0],line[5] = 1,usd
    line[6:10],line[10:14] = raw,cross


def test_lag():
    d=market()
    setday(d,11,0,1,1)
    setday(d,12,0,-1,-1)
    d['c'][11,0]=101
    assert list(ex(d,'A')['reasons'][12,:3])==[1,0,0]
    d['fresh'][6,0]=False
    assert not ex(d,'A')['reasons'][12].any()


def test_after():
    d=market()
    setday(d,13,0,-1,-1)
    setday(d,14,0,1,1)
    d['c'][12,0]=102
    assert ex(d,'E')['reasons'][14,0]
    assert not ex(d,'B')['reasons'][14,0]
    d['metals'][13]=0
    assert not ex(d,'E')['reasons'][14,0]


def test_common():
    d=market()
    for i in [11,12]:
        setday(d,i,0,1,1)
    d['c'][11,:8]=101
    assert not ex(d,'C')['reasons'][12].any()
    d['c'][11,8]=101
    assert ex(d,'C')['reasons'][12].sum()==3

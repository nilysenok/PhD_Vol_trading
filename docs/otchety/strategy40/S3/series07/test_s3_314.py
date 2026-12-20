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
    check(314,d,keys="ABCDEFGIJ",cuts=(12,63,137))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(314,d,data(d),(r,m),k,lag)


def market():
    d=uniform()
    d['metals']=np.zeros((len(d['row']),18))
    return d


def setday(d,t,usd,raw,cross):
    line = d['metals'][t]
    line[0],line[5] = 1,usd
    line[6:10],line[10:14] = raw,cross


def test_currency():
    d=market()
    setday(d,12,1,1,[-1,-1,0,1])
    assert not ex(d,'A')['reasons'][12].any()
    assert ex(d,'G')['reasons'][12].sum()==3
    d['metals'][12,12]=-1
    assert ex(d,'A')['reasons'][12].sum()==3


def test_recovery():
    d=market()
    setday(d,14,-1,-1,1)
    d['c'][13,0]=99
    assert not ex(d,'B')['reasons'][14].any()
    assert ex(d,'I')['reasons'][14,0]
    d['metals'][14,12]=0
    assert ex(d,'B')['reasons'][14,0]
    d['metals'][14]=0
    assert not ex(d,'B')['reasons'][14].any()


def test_loss():
    d=market()
    d['c'][13,:]=102
    d['c'][13,0]=101
    setday(d,13,1,1,1)
    setday(d,14,1,1,[-1,-1,1,1])
    assert ex(d,'C')['reasons'][14,0]
    assert not ex(d,'F')['reasons'][14].any()
    d['metals'][13]=0
    assert not ex(d,'C')['reasons'][14].any()

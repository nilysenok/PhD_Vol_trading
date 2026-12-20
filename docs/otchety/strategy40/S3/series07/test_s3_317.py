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
    check(317,d,keys="ABCDEFGIJ",cuts=(12,63,137))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(317,d,data(d),(r,m),k,lag)


def market():
    d=uniform()
    d['metals']=np.zeros((len(d['row']),18))
    return d


def setday(d,t,usd,raw,cross):
    line = d['metals'][t]
    line[0],line[5] = 1,usd
    line[6:10],line[10:14] = raw,cross


def test_break():
    d=market()
    setday(d,13,1,1,1)
    setday(d,14,1,-1,-1)
    d['metals'][13,14:]=.01
    d['metals'][14,14:]=-.02
    d['c'][12,0]=101
    assert ex(d,'A')['reasons'][14,0]
    assert not ex(d,'G')['reasons'][14,0]


def test_down():
    d=market()
    d['c'][13]=99
    d['c'][13,1]=101
    setday(d,14,1,-1,-1)
    assert list(ex(d,'B')['reasons'][14,:3])==[1,0,1]
    assert list(ex(d,'I')['reasons'][14,:3])==[1,1,1]


def test_lock():
    d=market()
    d['hour_k'][14:17,:,0]=False
    setday(d,15,1,1,1)
    setday(d,16,-1,-1,-1)
    setday(d,18,1,1,1)
    x=ex(d,'C')
    assert list(x['reasons'][15:19,0])==[0,1,1,0]
    assert not ex(d,'C',((12,[0]),(16,[]),(17,[0])))['reasons'][17,0]


def test_breadth():
    d=market()
    d['hour_k'][14:17,:,0]=False
    d['c'][14,:10]=102
    setday(d,15,0,1,1)
    setday(d,16,0,1,1)
    assert ex(d,'F')['reasons'][16,0]
    assert not ex(d,'C')['reasons'][16,0]

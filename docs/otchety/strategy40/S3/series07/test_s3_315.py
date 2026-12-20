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
    check(315,d,keys="ABCDEFGIJ",cuts=(12,63,137))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(315,d,data(d),(r,m),k,lag)


def market():
    d=uniform()
    d['metals']=np.zeros((len(d['row']),18))
    return d


def setday(d,t,usd,raw,cross):
    line = d['metals'][t]
    line[0],line[5] = 1,usd
    line[6:10],line[10:14] = raw,cross


def basket(d,i,raw):
    setday(d,i,0,np.sign(raw),np.sign(raw))
    d['metals'][i,14:]=np.asarray(raw)*.01


def test_split():
    d=market()
    basket(d,11,[1]*4)
    basket(d,12,[-1,1,-1,1])
    assert ex(d,'A')['reasons'][12].sum()==3
    d['metals'][11]=0
    assert not ex(d,'A')['reasons'][12].any()


def test_single():
    d=market()
    for values,flag in (([5,-2,1,-1],1),([-2,5,-1,1],1),([3,3,-2,-1],0),([3,0,-2,-1],0)):
        basket(d,12,values)
        assert ex(d,'B')['reasons'][12,0]==flag


def test_held():
    d=market()
    basket(d,13,[-1,4,5,6])
    basket(d,14,[1,1,1,1])
    d['c'][13,0]=99
    assert not ex(d,'C')['reasons'][14,0]
    assert ex(d,'J')['reasons'][14,0]
    d['metals'][14]=0
    assert not ex(d,'J')['reasons'][14,0]

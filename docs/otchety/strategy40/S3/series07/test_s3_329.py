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
    d["balances"]=np.zeros((len(offset),20))
    d["balances"][:,:11]=rng.integers(-1,2,(len(offset),11))
    d["balances"][:,0]=offset>2
    d["balances"][:,5]=offset>5
    d["balances"][offset<=2]=0
    d["balances"][:,16]=offset==3
    check(329,d,keys="ABCDEFGIJ",cuts=(12,63,137))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(329,d,data(d),(r,m),k,lag)


def market():
    d=uniform()
    d['balances']=np.zeros((len(d['row']),20))
    return d


def setday(d,i,t=-1,m=-1,old=-1):
    d['balances'][i,:11]=[1,t,m,t,m,1,old,old,old,old,old]


def test_recovery():
    d=market()
    setday(d,12,t=0)
    setday(d,13,t=1)
    result=ex(d,'A')
    assert result['reasons'][12].sum()==3 and not result['reasons'][13].any()
    assert result['team'][13].sum()==3
    d['balances'][12,5]=0
    assert not ex(d,'A')['reasons'][12].any() and ex(d,'D')['reasons'][12].sum()==3


def test_above():
    d=market()
    setday(d,14,t=1,m=1)
    d['c'][13,1]=99
    d['balances'][14,9]=0
    assert ex(d,'B')['reasons'][14,1]
    d['balances'][14,9]=1
    assert not ex(d,'B')['reasons'][14].any()
    assert ex(d,'E')['reasons'][14,1]
    d['fresh'][12,1]=False
    assert not ex(d,'E')['reasons'][14].any()


def test_not_full():
    d=market()
    setday(d,12,t=1,m=1)
    d['c'][11,:3]=101
    d['hh'][11,1]=d['hh'][11,0]
    assert list(ex(d,'C')['reasons'][12,:3])==[0,0,1]
    d['balances'][12,10]=0
    assert not ex(d,'C')['reasons'][12].any() and ex(d,'F')['reasons'][12,2]
    d['balances'][12]=0
    d['balances'][12,16]=1
    assert ex(d,'J')['reasons'][12,2]
    d['fresh'][6,8:]=False
    assert not ex(d,'J')['reasons'][12].any()

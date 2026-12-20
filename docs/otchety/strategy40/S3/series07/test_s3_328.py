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
    check(328,d,keys="ABCDEFGIJ",cuts=(12,63,137))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(328,d,data(d),(r,m),k,lag)


def market():
    d=uniform()
    d['balances']=np.zeros((len(d['row']),20))
    return d


def setday(d,i,t=-1,m=-1,old=-1):
    d['balances'][i,:11]=[1,t,m,t,m,1,old,old,old,old,old]


def test_fixed_total():
    from balances7 import directions
    from decimal import Decimal
    prior,high,equal=((None,Decimal(50),Decimal(k)) for k in (20,21,20))
    assert directions(prior,high)==(0,1,-1,1)
    assert directions(high,prior)==(0,-1,1,-1)
    assert directions(prior,equal)==(0,0,0,0)
    d=market()
    setday(d,12)
    d['balances'][12,1:5]=directions(prior,high)
    d['c'][11,0]=99
    assert list(ex(d,'A')['reasons'][12,:3])==[1,0,0]
    assert not ex(d,'D')['reasons'][12].any()
    d['fresh'][10,0]=False
    assert not ex(d,'A')['reasons'][12].any()


def test_leader():
    d=market()
    setday(d,14)
    d['balances'][14,3]=1
    d['hh'][13,1]=d['hh'][13,0]
    assert list(ex(d,'B')['reasons'][14,:3])==[0,1,1]
    assert ex(d,'E')['reasons'][14].sum()==3
    d['balances'][14,3]=0
    assert ex(d,'B')['reasons'][14].sum()==3


def test_switch():
    d=market()
    setday(d,14)
    d['balances'][14,8]=1
    d['c'][13,2]=99
    d['hh'][13,2]=.12
    assert ex(d,'C')['reasons'][14,2] and not ex(d,'F')['reasons'][14,2]
    d['balances'][14,5]=0
    assert not ex(d,'C')['reasons'][14].any()
    d['balances'][14]=0
    d['balances'][14,16]=1
    assert ex(d,'J')['reasons'][14,2]
    d['fresh'][8,8:]=False
    assert not ex(d,'J')['reasons'][14,2]

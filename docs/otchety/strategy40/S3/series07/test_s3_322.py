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
    d["fomc"]=np.column_stack([np.ones(len(offset),int),offset==0,offset==1,np.arange(len(offset))%7,1+np.arange(len(offset))%30,np.roll(offset==0,1)])
    d["fomc"][::13]=0
    check(322,d,keys="ABCDEFGIJ",cuts=(12,63,137))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(322,d,data(d),(r,m),k,lag)


def market():
    d=uniform()
    d['fomc']=np.zeros((len(d['row']),6),int)
    for i in np.flatnonzero(d['row']):
        d['fomc'][i,3:5]=i%7,1+i%30
    return d


def setday(d,i,end=1,start=0,week=2,day=10,after=0):
    d['fomc'][i]=[1,end,start,week,day,after]


def sold():
    d=market()
    d['hour_k'][13,:,0]=False
    d['hour_o'][13,2,0]=99
    setday(d,14)
    return d


def test_loss():
    d=sold()
    assert ex(d,'A')['reasons'][14,0]
    assert not ex(d,'D')['reasons'][14,0]
    d['hour_o'][13,2,0]=100
    assert not ex(d,'A')['reasons'][14,0]
    assert ex(d,'D',((14,[0]),))['reasons'][14,0]


def test_wait():
    d=sold()
    d['hour_c'][13,8,0]=99
    d['hour_c'][14,8,0]=np.nan
    assert list(ex(d,'B')['team'][14:17,0])==[False,False,True]
    d['hour_c'][15,8,0]=98
    assert ex(d,'B',((12,[0]),(15,[]),(16,[0])))['team'][16,0]
    assert not ex(d,'E')['reasons'][14,0]


def test_high():
    d=sold()
    setday(d,14,end=0)
    setday(d,15)
    assert list(ex(d,'C')['reasons'][15,:3])==[1,0,0]
    assert list(ex(d,'F')['reasons'][15,:3])==[0,1,1]
    d['hour_c'][14,8,0]=101
    assert not ex(d,'C')['reasons'][15,0]

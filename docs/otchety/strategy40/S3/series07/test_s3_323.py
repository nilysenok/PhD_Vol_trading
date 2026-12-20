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
    check(323,d,keys="ABCDEFGIJ",cuts=(12,63,137))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(323,d,data(d),(r,m),k,lag)


def market():
    d=uniform()
    d['fomc']=np.zeros((len(d['row']),6),int)
    for i in np.flatnonzero(d['row']):
        d['fomc'][i,3:5]=i%7,1+i%30
    return d


def setday(d,i,end=1,start=0,week=2,day=10,after=0):
    d['fomc'][i]=[1,end,start,week,day,after]


def test_post():
    d=market()
    setday(d,12,0,0,3,after=1)
    d['hour_o'][12,0,0]=105
    rights=((13,[0,1]),)
    assert ex(d,'A',rights)['reasons'][13,0]
    assert not ex(d,'D',rights)['reasons'][13,0]
    setday(d,12,0,0,3)
    assert ex(d,'D',rights)['reasons'][13,0]
    assert not ex(d,'A',rights)['reasons'][13,0]
    d['hour_o'][12,0,8:]=np.nan
    assert not ex(d,'G',rights)['reasons'][13,0]


def test_recovery():
    d=market()
    setday(d,13,0,0,4,after=1)
    d['hour_o'][13,0]=99
    d['hour_c'][13,8,1]=99
    assert list(ex(d,'B')['reasons'][14,:3])==[0,1,0]
    d['hour_c'][13,8,8:]=99
    assert not ex(d,'B')['reasons'][14].any()


def test_overtake():
    d=market()
    setday(d,13,0,0,4,after=1)
    d['hour_o'][13,0,:2]=98
    d['hour_c'][13,8,1]=98
    assert list(ex(d,'C')['reasons'][14,:3])==[0,1,0]
    d['hour_c'][12,8,1]=np.nan
    assert not ex(d,'C')['reasons'][14].any()

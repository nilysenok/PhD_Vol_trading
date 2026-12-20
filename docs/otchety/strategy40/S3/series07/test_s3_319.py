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
    d["schedule"]=np.column_stack([np.ones(len(offset),int),offset==0,offset,np.arange(len(offset))%7])
    d["schedule"][::13]=0
    check(319,d,keys="ABCDEFGIJ",cuts=(12,63,137))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(319,d,data(d),(r,m),k,lag)


def market():
    d=uniform()
    d['schedule']=np.zeros((len(d['row']),4),int)
    return d


def setday(d,i,h,w):
    d['schedule'][i]=[1,h==0,h,w]


def test_clock():
    d=market()
    setday(d,11,0,4)
    d['hour_c'][11,2:4,0]=101
    assert list(ex(d,'A')['reasons'][12,:3])==[1,0,0]
    d['hour_c'][11,3,0]=np.nan
    assert not ex(d,'A')['reasons'][12].any()
    assert ex(d,'G')['reasons'][12].sum()==2


def test_last():
    d=market()
    setday(d,13,0,4)
    d['hour_c'][13,8,:2]=99
    d['hour_c'][13,3,0]=98
    assert ex(d,'I')['reasons'][14,0]
    assert not ex(d,'B')['reasons'][14].any()
    d['hour_c'][13,3,0]=101
    assert list(ex(d,'B')['reasons'][14,:3])==[1,0,0]


def test_both():
    d=market()
    setday(d,13,7,4)
    d['hour_c'][13,2,:9]=101
    assert ex(d,'F')['reasons'][14].sum()==3
    assert not ex(d,'C')['reasons'][14].any()
    setday(d,13,0,4)
    assert ex(d,'C')['reasons'][14].sum()==3

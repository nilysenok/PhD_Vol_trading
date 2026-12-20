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
    check(320,d,keys="ABCDEFGIJ",cuts=(12,63,137))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(320,d,data(d),(r,m),k,lag)


def market():
    d=uniform()
    d['schedule']=np.zeros((len(d['row']),4),int)
    return d


def setday(d,i,h,w):
    d['schedule'][i]=[1,h==0,h,w]


def test_weak():
    d=market()
    setday(d,13,0,4)
    d['hour_c'][12:15,8,0]=[99,98,99]
    assert list(ex(d,'A')['reasons'][13:16,0])==[1,1,0]
    assert not ex(d,'D')['reasons'][14,0]
    assert not ex(d,'G')['reasons'][13,0]
    setday(d,13,5,4)
    assert ex(d,'G')['reasons'][14,0]
    assert not ex(d,'A')['reasons'].any()


def test_growth():
    d=market()
    setday(d,12,0,4)
    d['hour_c'][12,8,:]=101
    d['hour_c'][13,8,0]=102
    r=ex(d,'B')['team']
    assert list(r[12:15,0])==[False,False,True]
    assert not r[14,1]
    assert ex(d,'E')['team'][13,0]
    d['hour_c'][13,8,8:]=np.nan
    assert not ex(d,'B')['team'][14,0]
    assert ex(d,'B',((12,[0]),(13,[]),(14,[0])))['team'][14,0]


def test_afternoon():
    d=market()
    setday(d,13,0,4)
    d['hour_c'][13,3,:3]=[99,100,np.nan]
    d['hour_c'][14,8,1]=101
    r=ex(d,'C')
    assert list(r['reasons'][14,:3])==[0,1,0]
    assert r['team'][15,1]
    d['hour_o'][13,:,0]=np.nan
    d['hour_c'][13,:,0]=np.nan
    q=ex(d,'C')
    assert q['reasons'][14,0] and q['team'][15,0]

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
    d["index_notice"]=np.zeros((len(offset),11),int)
    t=np.arange(len(offset))
    d["index_notice"][:,0]=offset!=0
    d["index_notice"][:,1:3]=rng.integers(0,4,(len(offset),2))
    d["index_notice"][:,6:8]=np.column_stack([1+(t//16)%12,1+t%27])
    d["index_notice"][::13]=0
    check(326,d,keys="ABCDEFGIJ",cuts=(12,63,137))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(326,d,data(d),(r,m),k,lag)


def market():
    d=uniform()
    d['index_notice']=np.zeros((len(d['row']),11),int)
    return d


def setday(d,i,a=1,b=1,month=3,day=10):
    d['index_notice'][i,:8]=[1,a,b,a+b,2,16,month,day]


from datetime import date


def window():
    d=market()
    p=date(2015,2,27).toordinal()
    for i in [12,13,14,15]:
        setday(d,i,day=[2,10,15,16][i-12])
        d['index_notice'][i,9:]=p,p+17
    d['index_notice'][11,6:8]=2,27
    d['index_notice'][15,0]=0
    d['index_notice'][15,8]=1
    return d


def test_before():
    d=window()
    d['hour_c'][11,8,0]=95
    d['hour_c'][14,8,0]=102
    rights=((16,[0]),)
    assert ex(d,'A',rights)['reasons'][16,0]
    assert not ex(d,'D',rights)['reasons'][16,0]
    d['index_notice'][11,7]=26
    assert not ex(d,'A',rights)['reasons'][16,0]


def test_down():
    d=window()
    d['hour_c'][15,8,:10]=99
    d['hour_c'][15,8,2]=101
    assert list(ex(d,'B')['reasons'][16,:3])==[1,1,0]
    assert ex(d,'E')['reasons'][16].sum()==3
    d['index_notice'][15,1:3]=0
    assert not ex(d,'B')['reasons'][16].any()
    assert ex(d,'I')['reasons'][16].sum()==3


def test_former_head():
    d=window()
    d['hour_k'][14:16,:,0]=False
    d['c'][14,1]=105
    d['hh'][14,1]=1.
    assert ex(d,'C')['reasons'][16,0]
    assert not ex(d,'C',((16,[0]),))['reasons'][16,0]
    d['hh'][14,1]=.80
    assert not ex(d,'C')['reasons'][16,0]

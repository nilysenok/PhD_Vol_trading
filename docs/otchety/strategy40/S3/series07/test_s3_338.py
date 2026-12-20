import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    check(338,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(338,d,data(d),(r,m),k,lag)


from test_s3_330 import history


def test_free():
    d=history()
    event=((120,[0,1]),(132,[0,1,2]))
    for k in 'ADG':
        assert ex(d,k,event)['reasons'][132,2]
    d['hour_c'][131,8,2]=101
    assert not ex(d,'G',event)['reasons'][132,2] and ex(d,'A',event)['reasons'][132,2]
    d['hour_c'][127,3,2]=np.nan
    assert not ex(d,'D',event)['reasons'][132,2]


def test_coincident_down():
    d=history()
    event=((120,[0,1,2]),)
    d['hour_o'][131,0,2]=99
    assert ex(d,'E',event)['reasons'][132,2] and not ex(d,'I',event)['reasons'][132,2]
    d['hour_o'][131,0,0]=99
    assert ex(d,'B',event)['reasons'][132,2]
    d['hour_o'][131,0,1]=np.nan
    assert not ex(d,'B',event)['reasons'][132,2]


def test_up():
    d=history()
    event=((120,[0,1]),(132,[0,1,2]))
    d['hour_o'][130:132,0,2]=101
    for k in 'CFJ':
        assert ex(d,k,event)['reasons'][132,2]
    d['hour_o'][130,0,2]=100
    assert not ex(d,'C',event)['reasons'][132,2]
    assert ex(d,'F',event)['reasons'][132,2]

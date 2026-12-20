import numpy as np
import flow8
from driver8 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    d["ru"]=np.tile([1,1,1],(len(d["row"]),1))
    check(352,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(352,d,data(d),(r,m),k,lag)


def tape():
    d=uniform()
    d['ru']=np.zeros((len(d['row']),3),int)
    d['ru'][26]=[1,1,-1]
    d['c'][24]=105
    return d


def test_new():
    d=tape()
    e=((26,[0,1,2]),)
    d['hh'][24:26,0]=.4
    assert ex(d,'A',e)['reasons'][26,0]==1
    d['ru'][26,1]=0
    assert not ex(d,'A',e)['reasons'].any()
    assert ex(d,'D',e)['reasons'][26,0]==1
    d['ru'][26,2]=0
    assert not ex(d,'D',e)['reasons'].any()
    assert ex(d,'G',e)['reasons'][26,0]==1
    d['hh'][25,0]=.9
    assert not ex(d,'G',e)['reasons'].any()


def test_hold():
    d=tape()
    assert not ex(d,'C')['reasons'].any()
    d['ru'][26,2]=0
    assert ex(d,'C')['reasons'][26,0]==1
    assert not ex(d,'F')['reasons'].any()
    assert ex(d,'J')['reasons'][26,0]==1
    d['c'][22,0]=106
    assert ex(d,'F')['reasons'][26,0]==1
    d['fresh'][22,8:]=False
    assert not ex(d,'F')['reasons'].any()


def test_swap():
    d=tape()
    d['hh'][25,3:5]=1
    d['k'][25,:2]=False
    d['hour_k'][25,:,:2]=False
    for lag in ((1,1),(2,1),(1,2),(2,2)):
        v=ex(d,'B',lag=lag)
        assert v['reasons'][26,:5].tolist()==[0,1,0,2,0]
        assert v['fills'][26*9+1+lag[0],3]==1
    d['ru'][26,1]=0
    assert not ex(d,'B')['reasons'].any()
    assert ex(d,'E')['reasons'][26,3]==2
    d['ru'][26,1]=1
    assert ex(d,'I')['reasons'][26,1]==1
    d['hh'][24,3]=1
    assert not ex(d,'B')['reasons'].any()


def test_total():
    import admit8
    assert admit8.count(352)==1520

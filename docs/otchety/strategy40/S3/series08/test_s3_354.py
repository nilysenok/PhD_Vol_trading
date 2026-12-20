import numpy as np
import flow8
from driver8 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    d["ru"]=np.tile([1,-1,-1],(len(d["row"]),1))
    check(354,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(354,d,data(d),(r,m),k,lag)


def tape():
    d=uniform()
    d['ru']=np.zeros((len(d['row']),3),int)
    d['ru'][26]=[1,-1,-1]
    d['c'][24]=105
    return d


def test_new():
    d=tape()
    e=((26,[0,1,2]),)
    assert ex(d,'A',e)['reasons'][26,0]==1
    d['ru'][26,2]=0
    assert not ex(d,'A',e)['reasons'].any()
    assert ex(d,'D',e)['reasons'][26,0]==1
    d['ru'][26,1]=0
    assert not ex(d,'D',e)['reasons'].any()
    assert ex(d,'G',e)['reasons'][26,0]==1
    d['fresh'][23,8:]=False
    assert not ex(d,'G',e)['reasons'].any()


def test_repeat_and_change():
    d=tape()
    e=((12,[1]),(18,[]),(26,[1]))
    for lag in ((1,1),(2,1),(1,2),(2,2)):
        assert not ex(d,'A',e,lag)['reasons'].any()
    d['hour_k'][20,4,1]=False
    for lag in ((1,1),(2,1),(1,2),(2,2)):
        assert ex(d,'A',e,lag)['reasons'][26,1]==1


def test_overnight():
    d=tape()
    e=((26,[0,1,2]),)
    d['hour_o'][25,0,:3]=[99,103,np.nan]
    d['hour_c'][25,0,2]=np.nan
    assert ex(d,'B',e)['reasons'][26,:3].tolist()==[1,1,0]
    assert ex(d,'E',e)['reasons'][26,:3].tolist()==[0,1,0]
    d['ru'][26,2]=1
    assert ex(d,'B',e)['reasons'][26,:3].tolist()==[0,1,0]
    assert not ex(d,'I',e)['reasons'].any()


def test_breadth():
    d=tape()
    assert ex(d,'C')['reasons'][26,1]==1
    d['ru'][26,2]=0
    assert not ex(d,'C')['reasons'].any()
    assert ex(d,'F')['reasons'][26,1]==1
    d['c'][25,:9]=110
    assert not ex(d,'J')['reasons'].any()


def test_total():
    import admit8
    assert admit8.count(354)==1596

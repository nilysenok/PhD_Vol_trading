import numpy as np
import flow8
from driver8 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    d["bond"]=np.tile([1,-1,1,1],(len(d["row"]),1))
    d["bond"][::2]=[1,1,-1,-1]
    check(357,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(357,d,data(d),(r,m),k,lag)


def tape():
    d=uniform()
    d['bond']=np.zeros((len(d['row']),4),int)
    d['bond'][26]=[1,1,-1,1]
    d['c'][24]=105
    return d


def test_order():
    d=tape()
    e=((26,[0,1,2]),)
    d['hh'][25,:3]=1
    assert ex(d,'A',e)['reasons'][26,:3].tolist()==[0,1,1]
    d['c'][25,1]=110
    d['c'][25,2]=105
    assert not ex(d,'A',e)['reasons'].any()
    d['c'][25,2]=110
    d['bond'][26]=[1,1,1,1]
    assert not ex(d,'A',e)['reasons'].any()
    assert ex(d,'D',e)['reasons'][26,2]==1
    d['fresh'][23,8:]=False
    assert not ex(d,'G',e)['reasons'].any()


def test_loss():
    d=tape()
    d['bond'][26]=[1,-1,1,-1]
    d['c'][25,1]=103
    assert ex(d,'B')['reasons'][26,:3].tolist()==[1,0,1]
    d['bond'][26,3]=0
    assert ex(d,'B')['reasons'][26,:3].tolist()==[1,1,1]
    assert ex(d,'E')['reasons'][26,:3].tolist()==[1,0,1]


def test_swap():
    d=tape()
    d['hour_k'][25,:,0]=False
    d['k'][25,0]=False
    d['hh'][25,3:5]=1
    d['c'][25,3:5]=110
    for lag in ((1,1),(2,1),(1,2),(2,2)):
        v=ex(d,'C',lag=lag)
        assert v['reasons'][26,:5].tolist()==[1,0,0,2,0]
        assert v['fills'][26*9+1+lag[0],3]==1
    assert ex(d,'J')['reasons'][26,0]==1
    d['bond'][26,2]=0
    assert not ex(d,'C')['reasons'].any()
    assert ex(d,'F')['reasons'][26,3]==2


def test_total():
    import curve_admit8 as admission
    with admission.context():
        assert admission.a.count(357)==1743

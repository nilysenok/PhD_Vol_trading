import numpy as np
import flow8
from driver8 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    d["ru"]=np.tile([1,1,1],(len(d["row"]),1))
    check(351,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(351,d,data(d),(r,m),k,lag)


def tape():
    d=uniform()
    d['ru']=np.zeros((len(d['row']),3),int)
    d['ru'][26]=[1,1,1]
    d['c'][24]=105
    return d


def test_new():
    d=tape()
    d['hour_k'][24:26]=False
    d['hour_k'][25,8]=True
    d['k'][24]=False
    assert ex(d,'A')['reasons'][26,1]==1
    d['ru'][26,1]=0
    assert not ex(d,'A')['reasons'].any()
    assert ex(d,'D')['reasons'][26,1]==1
    d['ru'][26,2]=0
    assert not ex(d,'D')['reasons'].any()
    assert ex(d,'G')['reasons'][26,1]==1
    d['fresh'][23,8:]=False
    assert not ex(d,'G')['reasons'].any()


def test_hold():
    d=tape()
    assert ex(d,'B')['reasons'][26,1]==1
    d['ru'][26,2]=0
    assert not ex(d,'B')['reasons'].any()
    assert ex(d,'E')['reasons'][26,1]==1
    d['ru'][26,1]=-1
    assert ex(d,'B')['reasons'][26,1]==1
    assert not ex(d,'I')['reasons'].any()
    d['c'][25,9:]=110
    assert not ex(d,'B')['reasons'].any()


def test_swap():
    d=tape()
    d['hh'][25,3:5]=1
    d['c'][25,3:5]=104
    d['k'][25,0]=False
    d['hour_k'][25,:,0]=False
    for lag in ((1,1),(2,1),(1,2),(2,2)):
        v=ex(d,'C',lag=lag)
        assert v['reasons'][26,:5].tolist()==[1,0,0,2,0]
        assert v['fills'][26*9+1+lag[0],3]==1
    d['ru'][26,1]=0
    assert not ex(d,'C')['reasons'].any()
    assert ex(d,'F')['reasons'][26,3]==2
    d['ru'][26,1]=1
    assert ex(d,'J')['reasons'][26,0]==1
    d['c'][25,3:5]=100
    assert not ex(d,'C')['reasons'].any()


def test_observations():
    import stage351
    from datetime import date,timedelta
    from decimal import Decimal
    from admit8 import clock,count
    assert count(351)==1493
    days=[date(2017,11,1)+timedelta(days=i) for i in range(25)]
    rows=[(days[i],days[i-1],Decimal(v),None) for i,v in [(1,5),(2,6),(3,6),(15,5),(16,7),(17,6)]]
    view=clock.history('ruonia',rows)
    test=stage351.prepared(351,None,view,days,None,None)['features']['ru']
    assert test[4].tolist()==[1,1,0] and test[18].tolist()==[1,1,-1]
    assert not test[5:18].any()
    truncated=stage351.prepared(351,None,view,days[:17],None,None)['features']['ru']
    np.testing.assert_array_equal(test[:17],truncated)

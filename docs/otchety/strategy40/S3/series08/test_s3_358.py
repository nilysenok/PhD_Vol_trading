import numpy as np
import flow8
from driver8 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    d["bond"]=np.tile([1,-1,1,6],(len(d["row"]),1))
    d["bond"][::2]=[1,1,1,6]
    check(358,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(358,d,data(d),(r,m),k,lag)


def tape():
    d=uniform()
    d['bond']=np.zeros((len(d['row']),4),int)
    d['bond'][26]=[1,-1,1,20]
    d['c'][24]=105
    return d


def test_bounce():
    d=tape()
    e=((26,[0,1,2]),)
    assert ex(d,'A',e)['reasons'][26,0]==1
    d['bond'][26,2]=-1
    assert not ex(d,'D',e)['reasons'].any()
    assert ex(d,'A',e)['reasons'][26,0]==1
    d['bond'][26,1]=1
    assert not ex(d,'A',e)['reasons'].any()
    assert ex(d,'G',e)['reasons'][26,0]==1


def test_follower():
    d=tape()
    d['hour_k'][25,:,0]=False
    d['k'][25,0]=False
    d['hour_k'][24,:,1]=False
    d['k'][24,1]=False
    d['c'][25,1]=106
    assert ex(d,'E')['reasons'][26,1]==1
    assert not ex(d,'B')['reasons'].any()
    d['bond'][26,1]=1
    assert ex(d,'B')['reasons'][26,1]==1
    d['fresh'][23,8:]=False
    assert not ex(d,'I')['reasons'].any()


def test_swap():
    d=tape()
    e=((26,[0,1,2]),)
    d['hh'][25,3:5]=1
    d['c'][20,3:5]=110
    for lag in ((1,1),(2,1),(1,2),(2,2)):
        v=ex(d,'C',e,lag)
        assert v['reasons'][26,:5].tolist()==[1,0,0,2,0]
        assert v['fills'][26*9+1+lag[0],3]==1
    assert ex(d,'J',e)['reasons'][26,0]==1
    d['fresh'][25,3]=False
    assert not ex(d,'C',e)['reasons'].any()
    d['fresh'][20,3]=False
    assert ex(d,'F',e)['reasons'][26,4]==2


def test_anchor():
    from test_s3_356 import view_for
    from datetime import date
    from curve_admit8 import a,context
    import stage358
    dates=[date(2018,1,i) for i in [3,4,5,8,9,10,11,12]]
    measure=[dates[i] for i in (0,1,2,6)]
    obs=stage358.prepared(358,None,view_for(measure),dates,None,None)['features']['bond']
    assert obs[3].tolist()==[1,1,1,1] and not obs[4:].any()
    with context():
        assert a.count(358)==1770

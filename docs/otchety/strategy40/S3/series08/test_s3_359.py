import numpy as np
import flow8
from driver8 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    d["bond"]=np.tile([1,-1,1,1],(len(d["row"]),1))
    d["bond"][::2]=[1,1,-1,-1]
    check(359,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(359,d,data(d),(r,m),k,lag)


def tape():
    d=uniform()
    d['bond']=np.zeros((len(d['row']),4),int)
    d['bond'][26]=[1,-1,1,1]
    d['c'][24]=105
    return d


def test_order():
    d=tape()
    e=((26,[0,1,2]),)
    assert ex(d,'A',e)['reasons'][26,0]==1
    assert not ex(d,'D',e)['reasons'].any()
    d['bond'][26]=[1,1,1,0]
    assert not ex(d,'A',e)['reasons'].any()
    assert ex(d,'D',e)['reasons'][26,0]==1
    d['c'][25,8:]=110
    assert not ex(d,'G',e)['reasons'].any()


def test_hold():
    d=tape()
    d['c'][25,2:]=110
    d['c'][23,2]=110
    assert ex(d,'B')['reasons'][26,:3].tolist()==[1,1,1]
    assert not ex(d,'E')['reasons'].any()
    d['fresh'][24,8:]=False
    assert not ex(d,'I')['reasons'].any()


def test_swap():
    d=tape()
    e=((26,[0,1,2]),)
    d['hh'][25,3:5]=1
    d['c'][25,3:5]=110
    for lag in ((1,1),(2,1),(1,2),(2,2)):
        v=ex(d,'C',e,lag)
        assert v['reasons'][26,:5].tolist()==[0,0,1,2,0]
        assert v['fills'][26*9+1+lag[0],3]==1
    assert ex(d,'J',e)['reasons'][26,2]==1
    d['bond'][26,3]=0
    assert not ex(d,'C',e)['reasons'].any()
    assert ex(d,'F',e)['reasons'][26,3]==2


def test_line():
    import stage359
    from decimal import Decimal
    from curve_admit8 import a,context
    def anchor(*args):
        return (None,*map(Decimal,args))
    point=anchor('4','4','4')
    assert stage359.bend(point,anchor('5','5','5'))==0
    assert stage359.bend(point,anchor('4','4.07','4.39'))==0
    assert stage359.bend(point,anchor('4','4.08','4.39'))>0
    assert stage359.bend(point,anchor('4','4.06','4.39'))<0
    assert stage359.bend(point,anchor('6','5.93','5.61'))==0
    with context():
        assert a.count(359)==1863


def test_versions(tmp_path):
    import stage359,curve8,review8
    from test_s3_356 import view_for
    from test_s3_350 import date,mockrows
    d,b,days,_=mockrows(date(2021,1,1))
    v=view_for(days[::2])
    feeds,stats=curve8.deliver(v,days,stage359.bow)
    assert len(stats['revision_days'])==1
    feed=feeds[0][1]
    tests,_=stage359.queries(d,b,days,feed)
    for i,j,price,r in tests:
        assert r.x[-4:]==(feed[i,5],feed[i,6],feed[i,7],feed[i,0])
        assert r.z==(feed[i,2],)
    ev=stage359.prepared(359,tmp_path,v,days,d,b)['evidence']
    assert len(ev['screens'])==6
    with np.load(tmp_path/'normal.npz') as normal:
        for label,info in ev['screens'].items():
            with np.load(tmp_path/(label+'.npz')) as z:
                assert len(z['excluded'])==15
                assert len(review8.diagnostic(z,info['results'])[0])==6
                assert len(review8.overlap(z,normal))==8

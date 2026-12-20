import numpy as np
import flow8
from driver8 import compare,check
from test_s3_310 import uniform,sample,data
import pytest


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    d["bond"]=np.tile([1,-1,1,1],(len(d["row"]),1))
    d["bond"][::2]=[1,1,-1,-1]
    check(356,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(356,d,data(d),(r,m),k,lag)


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
    d['bond'][26]=[1,-1,1,-1]
    assert not ex(d,'A',e)['reasons'].any()
    assert ex(d,'G',e)['reasons'][26,0]==1
    d['fresh'][23,8:]=False
    assert not ex(d,'G',e)['reasons'].any()


def test_loss():
    d=tape()
    d['hour_o'][25,0,:3]=[99,100.1,np.nan]
    d['hour_c'][25,0,2]=np.nan
    assert ex(d,'B')['reasons'][26,:3].tolist()==[1,0,0]
    assert not ex(d,'E')['reasons'].any()
    d['bond'][26]=[1,1,-1,1]
    assert ex(d,'E')['reasons'][26,0]==1
    assert not ex(d,'B')['reasons'].any()


def test_swap():
    d=tape()
    e=((26,[0,1,2]),)
    d['hh'][24:26,3]=1
    for lag in ((1,1),(2,1),(1,2),(2,2)):
        v=ex(d,'C',e,lag)
        assert v['reasons'][26,:5].tolist()==[0,0,1,2,0]
        assert v['fills'][26*9+1+lag[0],3]==1
    assert ex(d,'J',e)['reasons'][26,2]==1
    d['hh'][24:26,4]=1
    assert not ex(d,'F',e)['reasons'].any()


def view_for(days):
    from decimal import Decimal
    from curve_admit8 import clock
    from datetime import timedelta
    data=[(t,Decimal(6),Decimal(7),Decimal(i+8)) for i,t in enumerate(days)]
    return clock.delayed(lambda d:data,tuple(t+timedelta(days=1) for t in days))


def test_delivery():
    import curve8
    from curve_admit8 import clock
    from datetime import date
    thu,fri,mon,tue,wed=[date(2018,1,i) for i in (4,5,8,9,10)]
    raw=[(thu,6,7,8),(fri,5,7,9)]
    view=clock.delayed(lambda d:raw,(fri,mon))
    days=[date(2014,12,29),fri,mon,tue,wed]
    feeds,coverage=curve8.deliver(view,days,curve8.slope)
    first,late=feeds[0][1],feeds[1][1]
    assert not first[:3].any() and not late[:4].any()
    assert first[3].tolist()==[1,-1,2,4,5,-1,1,1]
    np.testing.assert_array_equal(first[3],late[4])
    assert not first[4].any()
    assert coverage['normal']['first_known']==1


def test_versions():
    import curve8
    from datetime import date,timedelta
    marks=[date(2017,12,28),date(2017,12,29),date(2018,1,3),date(2018,1,4)]
    marks+=[date(2021,2,i) for i in (11,12,15,16,17)]
    days=[m+timedelta(days=2) for m in marks]
    view=view_for(marks)
    feeds,coverage=curve8.deliver(view,days,curve8.slope)
    normal,strict,clean=[f[:,0].tolist() for _,f,_ in feeds[::2]]
    assert normal==[0,1,1,1,0,1,1,1,1]
    assert strict==[0,0,0,1,0,1,1,1,1]
    assert clean==[0,0,0,1,0,1,0,1,1]
    assert coverage['revision_days']==['2021-02-17']
    triples,_=curve8.assemble(view,days,'clean',3)
    assert set(triples)=={8}
    short=curve8.slope(view_for(marks[:7]),days[:7],'normal')[0]
    np.testing.assert_array_equal(feeds[0][1][:7],short)


def test_age_and_packages():
    import curve8
    from datetime import date,timedelta
    start=date(2018,2,1)
    view=view_for([start+timedelta(days=i) for i in [0,1,3,14,16]])
    days=[start+timedelta(days=i) for i in [5,16,31,32]]
    feed,_,counts=curve8.slope(view,days,'normal')
    assert counts['first_multiple']==1 and counts['first_old']==2
    assert feed[:,0].tolist()==[1,0,0,0]


def test_gate(tmp_path,monkeypatch):
    from curve_admit8 import a,spec,context,clock
    import json
    folder=tmp_path/'356'/'01'
    folder.mkdir(parents=True)
    monkeypatch.setattr(flow8.s,'ROOT',tmp_path)
    with context():
        reg=a.manifest(356,'01')
        assert len(reg['previews'])==93 and a.count(356)==1716
        pins={'../../science/sources/'+k+'.py':v for k,v in a.PINS.items()}
        pins.update({'../../science/sources/'+k:v for k,v in spec().items() if k.endswith('.py')})
        pins['views356_01.json']=flow8.digest(a.record(356,'01'))
        row=dict(number=356,attempt='01',event='START',files=pins,external=reg)
        journal=folder/'journal.jsonl'
        permit=a.Permit(356,'01',folder,row)
        monkeypatch.setattr(a,'CURRENT',permit)
        def fake(gate):
            assert gate(spec())
            return lambda day:()
        monkeypatch.setattr(clock,'load',fake)
        with pytest.raises(AssertionError):
            permit.gate(spec())
        journal.write_text(json.dumps(dict(row,event='STOP')))
        with pytest.raises(AssertionError):
            permit.use(lambda v:v)
        journal.write_text(json.dumps(row))
        saved=permit.use(lambda v:v)
        assert not permit.started
        with pytest.raises(AssertionError):
            saved(None)
        pins['../../science/sources/curve_available.py']='0'*64
        journal.write_text(json.dumps(row))
        with pytest.raises(AssertionError):
            permit.use(lambda v:v)
        assert not permit.started


def test_six(tmp_path):
    import curve8,review8
    from test_s3_350 import date,mockrows
    d,b,days,_=mockrows(date(2021,1,1))
    v=view_for(days[::2])
    ev=curve8.before(356,tmp_path,v,days,d,b)['evidence']
    assert len(ev['screens'])==6
    with np.load(tmp_path/'normal.npz') as normal:
        for label,info in ev['screens'].items():
            with np.load(tmp_path/(label+'.npz')) as z:
                assert len(z['excluded'])==15
                assert len(review8.diagnostic(z,info['results'])[0])==6
                assert len(review8.overlap(z,normal))==8

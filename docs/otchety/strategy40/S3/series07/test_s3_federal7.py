from datetime import date,timedelta
from pathlib import Path
import tempfile
import numpy as np
import pytest
import stage321
from flow7 import s
from test_s3_clock7 import toy
from admit7 import clock
import federal7 as c


def plan(y,issued=None):
    if issued is None:
        issued=date(y-1,6,30)
    days=[date(y,1,1)+timedelta(days=x) for x in (4,28,40,67,103,114,208,289)]
    return [(issued,d,d+timedelta(days=1)) for d in days]


def source(*args):
    return clock.events(sum(args,[]),lag=2)


def test_announcements():
    dates=[date(2015,1,1)+timedelta(days=i) for i in range(-1,15)]
    view=source(plan(2015,dates[1]))
    a,b=c.projection(view,dates,0),c.projection(view,dates,1)
    assert list(a[:5,0])==[0,0,0,1,1]
    assert list(b[:5,0])==[0,0,0,0,1]
    assert not a[0].any()
    assert a[3,1]==a[5,1]==0 and a[5,2]==1
    assert a[6,1]==b[6,1]==1 and a[7,5]==1
    with pytest.raises(AssertionError):
        c.projection(source(plan(2015)[:-1]),dates,0)
    with pytest.raises(AssertionError):
        c.projection(clock.events(plan(2015,dates[1])),dates,0)


def test_year_and_missing():
    dates=[date(2015,12,31),date(2016,1,5),date(2016,1,8)]
    view=source(plan(2015),plan(2016))
    a=c.projection(view,dates,0)
    assert list(a[:,0])==[1,1,1]
    assert list(a[:,5])==[0,0,1]
    assert list(c.projection(view,dates,1)[:,5])==[0,0,1]
    b=c.projection(source(plan(2015)),dates,0)
    assert list(b[:,0])==[1,0,0]
    np.testing.assert_array_equal(b[:1],a[:1])


def test_flow():
    d,dates,rights=toy()
    with tempfile.TemporaryDirectory(dir=s.ROOT) as folder,stage321.context():
        path=Path(folder)
        evidence=c.before(321,path,source(plan(2015)),dates,d,rights)['evidence']
        first=dict(number=321,attempt='01',external=stage321.a.manifest(321,'01'))
        verified=c.verify(first,dict(evidence=evidence,candidates={}),path,lambda k,r:str(len(r)))
        assert 'Z меняется в 0' in verified
        assert evidence['coverage']['changed_known']==1
        assert stage321.a.count(321)==412


def test_separated():
    d,dates,rights=toy()
    f=c.projection(source(plan(2015)),dates,0)
    flags=np.zeros((len(dates),5))
    flags[:,0]=f[:,0]
    rows,*_=c.screen7.panel(d,rights,dates,flags)
    first=c.project(rows,dates,f)
    assert any(r.x[-1] and r.z==(0.,) for r in first)
    assert any(r.x[-1] and r.z==(1.,) for r in first)
    f[:,1:3]=0
    second=c.project(rows,dates,f)
    assert all(r.x==v.x and v.z==(0.,) for r,v in zip(first,second))


def test_nearly_constant():
    # Nominally constant products, varying by one ulp only in training.
    near=np.nextafter(1.,2.)
    a=np.array([[1.,1.,1.,1.],[1.,near,near-1,-1.],[1.,1.,1.,1.]])
    b=np.array([[30.,40.,1.,0.]])
    x,y=c.stable_observed.standard(a,b,polynomial=True)
    assert x.shape==(3,2) and y.shape==(1,2)
    xx,yy=c.stable_observed.standard(a,np.vstack([b,[-1.,400.,0.,1.]]),polynomial=True)
    np.testing.assert_array_equal(x,xx)
    np.testing.assert_array_equal(y,yy[:1])
    v=np.tile([[-1.,-1.],[1.,near]],(64,1))
    products=c.stable_observed.c._quadratic
    p,q=c.stable_observed.standard(products(v),products(b[:,:2]),polynomial=True)
    assert p.shape==(128,2) and np.max(np.abs(q))<50


def test_constant_in_training():
    d,dates,rights=toy()
    f=c.projection(source(plan(2015)),dates,0)
    f[:,1:3]=0
    f[-1,1]=1
    flags=np.zeros((len(dates),5))
    flags[:,0]=f[:,0]
    rows,*_=c.screen7.panel(d,rights,dates,flags)
    scored=c.project(rows,dates,f)
    train=[r for r in scored if r.day<dates[-1]]
    test=[r for r in scored if r.day==dates[-1]]
    log=[]
    models,counts=c.tracing(log)(train,test,1.,True)
    assert log[0]['endings']==0 and np.isfinite(log[0]['peak'])
    c.metals7.exact(models,np.ones(len(test),bool))

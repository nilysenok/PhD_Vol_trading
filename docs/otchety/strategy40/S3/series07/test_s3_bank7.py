from datetime import date,timedelta
from decimal import Decimal
from pathlib import Path
import tempfile
import numpy as np
import stage327
import balances7 as bal
import review_bank7
import bank_forecast7
from test_s3_clock7 import toy
from flow7 import admit7 as a,s


def synthetic(days):
    return a.clock.levels([(d,Decimal(50+i%5),Decimal(20+i%3))
         for i,d in enumerate(days) if d.weekday()<5],bank=True)


def test_days():
    days=[date(2015,1,1)+timedelta(days=i) for i in range(-1,40)]
    first=date(2015,1,5)
    jan=lambda i:date(2015,1,i)
    rows=[(jan(i),Decimal(t),Decimal(m)) for i,t,m in [
        (5,100,10),(6,110,11),(7,90,20),(9,70,10),(10,60,8),(12,61,6),
        (13,55,7),(14,57,9),(20,59,9)]]
    view=a.clock.levels(rows,bank=True)
    b,stats=bal.projection(view,days)
    strict,_=bal.projection(view,days,True)
    assert not b[:7,0].any()
    assert list(b[7,:5])==[1,1,1,1,0] and not strict[7,0]
    assert b[8,5] and strict[8,0] and not strict[8,5]
    assert not b[9,0] and not b[11:14,0].any()
    assert b[14,0] and not b[14,5] and b[15,5]
    assert not b[21,0] and stats['stale']==1
    assert b[26,16] and not b[25,16]
    assert not strict[8,18]
    np.testing.assert_array_equal(b[:15],bal.projection(view,days[:15])[0])


def test_month_boundary():
    days=[date(2016,3,28)+timedelta(days=i) for i in range(12)]
    view=synthetic(days)
    x,_=bal.projection(view,days)
    assert not x[5:8,0].any() and x[9,0] and not x[9,5]
    selection=[days[i] for i in [0,1,2,7,8,9,10]]
    x,_=bal.projection(view,selection)
    late=bal.late(x,selection)
    assert late[3,13]==6 and not x[3,0]
    assert not bal.ordinary(date(2015,1,25)) and bal.ordinary(date(2015,1,26))


def test_flows():
    d,dates,rights=toy()
    view=synthetic(dates)
    with tempfile.TemporaryDirectory(dir=s.ROOT) as folder,stage327.context():
        root=Path(folder)
        info=bal.before(327,root,view,dates,d,rights)['evidence']
        first=dict(number=327,attempt='01',external=a.manifest(327,'01'))
        body=review_bank7.verify(first,dict(evidence=info,candidates={}),root,lambda h,r:str(len(r)))
        assert 'общих дат действия' in body and len(info['screens'])==4
        assert a.count(327)==689
        assert len(a.method(328,'01')['previews'])==71
        assert len(a.method(329,'01')['previews'])==27


def test_increment():
    d,dates,rights=toy()
    f,_=bal.projection(synthetic(dates),dates)
    flags=np.zeros((len(f),5))
    flags[:,0]=f[:,0]
    rows,*_=bank_forecast7.screen7.panel(d,rights,dates,flags)
    first,second=[bank_forecast7.project(n,rows,dates,f) for n in (327,328)]
    assert any(q.z[0] for q in first)
    for u,v in zip(first,second):
        assert u.z==(v.x[-2],*v.z)
        assert v.x[:-2]==u.x[:-1] and u.x[-1]==v.x[-1]
        if not v.x[-1]:
            assert v.z==(0.,) and not v.x[-2]

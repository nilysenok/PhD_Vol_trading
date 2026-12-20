from datetime import date,timedelta
from pathlib import Path
import tempfile
import numpy as np
import stage318
from flow7 import s
from test_s3_clock7 import toy
from admit7 import clock
import calendar7 as c


def source(dates):
    table=[(dates[0]-timedelta(days=14),dates[20])]
    for i in range(20,len(dates)-30,30):
        table.append((dates[i],dates[i+30]))
    return clock.events(table)


def test_edges():
    dates=[date(2015,1,1)+timedelta(days=i) for i in range(140)]
    events=source(dates)
    today=c.projection(events,dates,0)
    late=c.projection(events,dates,1)
    assert list(today[0,:3])==[1,0,20] and not late[0].any()
    assert list(today[20,:3])==[1,1,0]
    assert list(today[21,:3])==[1,0,29]
    assert list(late[21,:3])==[0,0,0]
    assert late[20,1]==1 and late[22,2]==28
    assert not today[-1,0]
    assert not c.continuity(dates,today,late)['normal']['inside_unknown']
    later=clock.events([(dates[0],dates[20])])
    assert not c.projection(later,dates,0)[0,0]


def test_year():
    dates=[date(2016,12,1)+timedelta(days=i) for i in range(140)]
    earlier=c.projection(source(dates),dates,0)
    assert list(earlier[31,:3])==[1,0,19]
    np.testing.assert_array_equal(earlier[:22],c.projection(source(dates[:52]),dates[:22],0))
    assert earlier[:,1].any()


def test_masks():
    d,dates,rights=toy()
    with tempfile.TemporaryDirectory(dir=s.ROOT) as folder,stage318.context():
        path=Path(folder)
        evidence=c.before(318,path,source(dates),dates,d,rights)['evidence']
        first=dict(number=318,attempt='01',external=stage318.a.manifest(318,'01'))
        verified=c.verify(first,dict(evidence=evidence,candidates={}),path,lambda k,r:str(len(r)))
        assert 'Z меняется в 0' in verified
        assert evidence['coverage']['changed_known']>0
        assert stage318.a.count(318)>=309


def test_independent_inputs():
    dates=[date(2017,1,1)+timedelta(days=i) for i in range(140)]
    table=c.projection(source(dates),dates,0)
    d,_,rights=toy()
    flags=np.zeros((len(dates),5))
    flags[:,0]=table[:,0]
    rows,*_=c.screen7.panel(d,rights,dates,flags)
    first=c.project(rows,dates,table)
    assert any(r.x[-1] and r.z==(0.,) for r in first)
    assert any(r.x[-1] and r.z==(1.,) for r in first)
    assert any(not r.x[-1] and r.z==(0.,) for r in first)
    table[:,1]=0
    second=c.project(rows,dates,table)
    assert all(r.x==v.x for r,v in zip(first,second))

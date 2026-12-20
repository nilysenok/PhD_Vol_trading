from datetime import date,timedelta
from pathlib import Path
import tempfile
import numpy as np
import pytest
import stage324
import index7 as c
import split_index7 as split
import review_index7 as review
from flow7 import s
from test_s3_clock7 import toy
from admit7 import clock


def source(p,n=18,added=('Мечел ап','Тест ао'),removed=('Группа ЛСР','Ещё ДР')):
    return p,p+timedelta(days=n),added,removed


def test_window():
    p=date(2015,2,27)
    days=[p,p+timedelta(days=3),p+timedelta(days=16),p+timedelta(days=18)]
    feed=clock.events([source(p)])
    a,b=c.projection(feed,days,0)[0],c.projection(feed,days,1)[0]
    assert list(a[:,0])==[0,1,1,0] and list(b[:,0])==[0,0,1,0]
    assert list(a[1,1:6])==[1,1,4,3,15] and list(a[:,8])==[0,0,0,1]
    assert not c.projection(feed,days[:1],0)[0][0,0]
    later=clock.events([source(p),source(date(2015,5,5))])
    np.testing.assert_array_equal(a,c.projection(later,days,0)[0])


def test_sides():
    p=date(2017,1,20)
    for left,right in [(('ЛСР и Мечел',),()),(('X',),('x',)),(('аО','АО'),()),(('?',),())]:
        with pytest.raises(AssertionError):
            c.notice(*source(p,added=left,removed=right))
    empty=c.notice(*source(p,added=(),removed=()))
    dropped=c.notice(*source(p,added=('МЕЧЕЛ ао',),removed=('ЛсР',)))
    stat=c.picture([empty,dropped,c.notice(*source(p))])
    assert stat['originally_empty']==stat['lost_all']==stat['external_both']==1


def test_temporal_split():
    d,dates,rights=toy()
    p=date(2015,3,24)
    events=clock.events([source(p)])
    f=c.projection(events,dates,0)[0]
    rows,*_=split.inputs(d,rights,dates,f)
    old=[r for r in rows if r.day.month<=3]
    assert any(r.x[-1] for r in old)
    assert not any(r.x[-1] for r in split.training(old,date(2015,4,1)))
    assert split.training(old,date(2015,5,1))==old
    for r in rows:
        assert bool(r.x[-1])==(p<r.day<p+timedelta(days=18))
        if not r.x[-1]:
            assert r.z==(0,0)


def test_controlled():
    d,dates,rights=toy()
    events=clock.events([source(date(2015,1,20),added=(),removed=()),
                         source(date(2015,3,24)),source(date(2015,4,29),added=())])
    a,b=[c.projection(events,dates,j)[0] for j in (0,1)]
    with tempfile.TemporaryDirectory(dir=s.ROOT) as folder,stage324.context():
        root=Path(folder)
        path=root/'index.npz'
        with path.open('xb') as f:
            np.savez_compressed(f,days=list(map(str,dates)),normal=a,late=b)
        screens=split.measure(root,d,rights,dates,a,b)
        assert any(z['notices']<z['before'] for z in screens['normal']['training'])
        assert not screens['normal']['training'][0]['notices']>1
        evidence=dict(screens=screens,calendar=c.digest(path),coverage={},late={},family='index')
        first=dict(number=324,attempt='01',external=stage324.a.manifest(324,'01'))
        text=review.verify(first,dict(evidence=evidence,candidates={}),root,lambda k,r:str(len(r)))
        assert 'Общее активное окно' in text and stage324.a.count(324)==515



def test_all_quarters():
    start=date(2015,1,1)
    dates=[start+timedelta(days=i) for i in range((clock.LAST-start).days+1)
           if (start+timedelta(days=i)).weekday()<5]
    notices=[]
    for i in range(28):
        p=date(2015+i//4,3*(1+i%4),1)-timedelta(days=2)
        a=int(i<17)+int(i<14)
        b=int(i<13 or 17<=i<24)+int(i<13 or 17<=i<20)
        notices.append(source(p,added=tuple('L'+str(j) for j in range(a)),
                              removed=tuple('R'+str(j) for j in range(b))))
    d,_,rights=toy()
    n=len(dates)
    data={k:np.resize(v,(n,)+v.shape[1:]) for k,v in d.items()}
    rights=np.resize(rights,(n,17))
    data['hour_o'][:]=100.
    with tempfile.TemporaryDirectory(dir=s.ROOT) as folder,stage324.context():
        root=Path(folder)
        built=c.before(324,root,clock.events(notices),dates,data,rights)
        evidence=built['evidence']
        assert evidence['coverage']['first_days']==28
        assert evidence['screens']['normal']['training'][-1]['notices']>=20
        first=dict(number=324,attempt='01',external=stage324.a.manifest(324,'01'))
        text=review.verify(first,dict(evidence=evidence,candidates={}),root,lambda k,r:str(len(r)))
        assert 'Общее активное окно' in text

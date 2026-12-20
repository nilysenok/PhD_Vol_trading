from datetime import date,timedelta
from decimal import Decimal
import json
import numpy as np
import pytest
import flow8
import admit8 as a
import predictions8 as forecasts
import review8
import screen8
from driver8 import check,compare
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d['ru']=np.tile([1,1],(len(d['row']),1))
    d['ru'][::2,1]=-1
    d['fresh'][20:115]=True
    check(350,d,keys="ABCDEFGIJ",cuts=(12,28,63,137,139))


def synthetic():
    d=uniform()
    d['ru']=np.zeros((len(d['row']),2))
    d['ru'][26]=[1,1]
    d['c'][25,3]=110
    d['hh'][25,3]=1
    d['c'][25,4:15]=102
    return d


def ex(d,k,events=((26,(0,1,2)),),lag=(1,1)):
    r,m=np.zeros_like(d['k']),np.zeros(len(d['row']),bool)
    for t,names in events:
        m[t]=True
        r[t:]=False
        r[t:,list(names)]=True
    return compare(350,d,data(d),(r,m),k,lag)


def test_replace():
    d=synthetic()
    for lag in ((1,1),(2,1),(1,2),(2,2)):
        out=ex(d,'C',lag=lag)
        assert out['reasons'][26,:4].tolist()==[1,0,0,2]
        assert out['orders'][26*9,3]==1
        assert out['fills'][26*9+1+lag[0],3]==1
        assert not out['team'][27,3]
    assert ex(d,'J')['reasons'][26,:4].tolist()==[1,0,0,0]
    assert not ex(d,'C',((12,[0,1,2]),))['reasons'].any()
    d['ru'][26,1]=0
    assert not ex(d,'C')['reasons'].any()
    assert ex(d,'F')['reasons'][26,3]==2
    d['ru'][26,0]=0
    assert not ex(d,'F')['reasons'].any()


def test_candidate_and_ties():
    d=synthetic()
    d['hh'][25,4]=1
    assert ex(d,'C')['reasons'][26,3]==2
    d['passed'][25,3]=False
    assert ex(d,'C')['reasons'][26,4]==2
    d['k'][25,4]=False
    assert not ex(d,'C')['reasons'].any()
    d['passed'][25,3]=True
    d['c'][20,3]=110
    assert not ex(d,'J')['reasons'].any()
    d['c'][20,3]=100
    d['hh'][25,:3]=1
    assert not ex(d,'F')['reasons'].any()


def test_block():
    d=synthetic()
    d['c'][25,2]=103
    assert ex(d,'A')['reasons'][26,:3].tolist()==[1,1,0]
    assert ex(d,'G')['reasons'][26,2]==1
    d['ru'][26,1]=-1
    assert not ex(d,'A')['reasons'].any()
    assert ex(d,'D')['reasons'][26,0]==1
    d['fresh'][23,8:]=False
    assert not ex(d,'D')['reasons'].any()


def test_exit():
    d=synthetic()
    d['c'][25,1]=99
    owners=((12,[0,1,2]),)
    assert ex(d,'B',owners)['reasons'][26,1]==1
    assert not ex(d,'B')['reasons'].any()
    d['c'][25,4:16]=100
    assert not ex(d,'B',owners)['reasons'].any()
    assert ex(d,'I',owners)['reasons'][26,1]==1


def test_publish():
    t=date(2017,11,1)
    days=[t+timedelta(days=i) for i in range(35)]
    rows=[(days[i],days[i-1],Decimal(v),None) for i,v in [(1,'5'),(2,'5'),(3,'5.01'),(14,'4'),(15,'4.2')]]
    view=a.clock.history('ruonia',rows)
    f,p,counts=screen8.projection(view,days)
    assert not f[:3].any() and p[3]==days[2] and f[3].tolist()==[1.,0.,0.,1.,5.]
    assert f[4,1]==1 and not f[5:16].any() and f[16,1]==1 and counts['zero']==1
    dates=[date(2014,12,30),t,days[4],days[23]]
    f,p,counts=screen8.projection(view,dates)
    assert counts['packages']==2 and f[2,1]==1 and not f[3].any()
    f2,_,_=screen8.projection(a.clock.history('ruonia',rows[:3]),days[:14])
    assert np.array_equal(f2,screen8.projection(view,days)[0][:14])
    with pytest.raises(AssertionError):
        screen8.projection(lambda d:tuple(rows),days)


def mockrows(start=date(2018,1,1)):
    d=uniform()
    base=np.zeros_like(d['k'])
    base[:,:3]=True
    days=[start+timedelta(days=i) for i in range(len(base))]
    feed=np.zeros((len(base),5))
    feed[::2]=[1,1,.05,1,5]
    feed[::4]=[1,-1,-.01,2,5]
    return d,base,days,feed


def test_no_future():
    d,base,days,f=mockrows()
    ix=43
    first=screen8.queries(d,base,days,f)[0]
    d['hour_o'][ix,1:]=np.nan
    d['hour_o'][ix+1:]=np.nan
    d['hour_c'][ix,1:]=np.nan
    d['k'][ix:]=False
    d['hh'][ix:]=np.nan
    d['c'][ix:]=np.nan
    after=screen8.queries(d,base,days,f)[0]
    assert [r for r in first if r[0]<=ix]==after


def test_censor():
    d,base,days,f=mockrows(date(2018,11,1))
    d['hour_o'][20,2,0]=np.nan
    d['hour_o'][43,2,1]=np.nan
    d['fresh'][30,1]=False
    tests,labels,stats,_,missing,prior=screen8.panel(d,base,days,f)
    assert len(missing)==2 and stats['censored_days']==2 and stats['cross']==15 and stats['edge']==15
    assert (days[38],'AFLT') not in labels
    assert not labels[days[20],'AFLT'].fee and not labels[days[20],'AFLT'].gross
    assert labels[days[20],'AFLT'].known==screen8.stamp(days[25],19)
    assert stats['missing_x']==6 and len(tests)>len(labels)


def test_fold_and_weights(tmp_path):
    d,b,days,f=mockrows()
    rng=np.random.default_rng(42)
    d['hour_o'][:,2]+=rng.normal(size=d['c'].shape)
    pub={day:(day-timedelta(days=1) if flag else None) for day,flag in zip(days,f[:,0])}
    def run(name):
        tests,labels,_,_,_,prior=screen8.panel(d,b,days,f)
        scores=forecasts.measure(tests,labels,tmp_path/name,prior,pub)
        json.dumps(scores,allow_nan=False,default=lambda v:v.item())
        with np.load(tmp_path/name) as z:
            assert len(z['excluded'])==15
            assert len(review8.diagnostic(z,scores)[0])==6
            assert len(review8.overlap(z,z))==8
            return z['forecast'],z['days'],scores['folds']
    forecasts1,dates,folds=run('first')
    for month,meta in folds.items():
        assert meta['last_known']<month and meta['days']>=63 and meta['train']>=128
    d['hour_o'][90:,2]+=30
    forecasts2,_,_=run('second')
    np.testing.assert_array_equal(forecasts1[dates<'2018-05'],forecasts2[dates<'2018-05'])


def test_no_support():
    d,b,days,f=mockrows()
    f[:100]=0.
    tests,labels,*_=screen8.panel(d,b,days,f)
    pub={day:(day-timedelta(days=1) if flag else None) for day,flag in zip(days,f[:,0])}
    scored,folds,_=forecasts.forecasts(tests,labels,pub)
    assert folds['2018-04-01']['support'] is None
    c=a.cond
    assert all(v[c.DELTA]==v[c.BASE] for r,v in scored if r.day.month==4)


def test_manifest():
    assert a.old_count()==1417
    assert len(a.manifest(350,'01')['previews'])==49
    assert a.count(350)==1466


def test_permit(tmp_path,monkeypatch):
    folder=tmp_path/'350'/'01'
    folder.mkdir(parents=True)
    monkeypatch.setattr(flow8.s,'ROOT',tmp_path)
    files={'../../science/sources/'+name+'.py':pin for name,pin in a.PINS.items()}
    files['views350_01.json']=flow8.digest(a.record(350,'01'))
    reg=a.manifest(350,'01')
    entry=dict(number=350,attempt='01',event='START',files=files,external=reg)
    p=a.Permit(350,'01',folder,entry)
    monkeypatch.setattr(a,'CURRENT',p)
    used=[]
    def fake(family,gate):
        assert family=='ruonia' and gate(reg['spec'])
        used.append(True)
        return lambda day:()
    monkeypatch.setattr(a.clock,'load',fake)
    with pytest.raises(AssertionError):
        p.gate(reg['spec'])
    journal=folder/'journal.jsonl'
    journal.write_text(json.dumps(dict(entry,event='STOP')))
    with pytest.raises(AssertionError):
        p.use(lambda view:None)
    assert p.started is False and not used
    journal.write_text(json.dumps(entry))
    saved=p.use(lambda view:view)
    assert p.started is False and len(used)==1
    with pytest.raises(AssertionError):
        saved(date(2017,1,1))
    with pytest.raises(AssertionError):
        p.gate(reg['spec'])
    def failing(*args):
        raise RuntimeError('loader')
    monkeypatch.setattr(a.clock,'load',failing)
    with pytest.raises(RuntimeError):
        p.use(lambda view:None)
    assert p.started is False
    files['views350_01.json']='0'*64
    journal.write_text(json.dumps(entry))
    with pytest.raises(AssertionError):
        p.use(lambda view:None)
    assert p.started is False

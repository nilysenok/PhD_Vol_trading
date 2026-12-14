"""Generated, isolated HOLD arithmetic, binding, calendar and publication."""
from fractions import Fraction as F
import json
import math
from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_hold_bound_author as a

D = ['2016-01-04','2016-01-05','2016-01-06']
ACTIVE = [True,False,True]
NET = [-.0005,0.,-.0005]


def tape():
    times = pd.to_datetime(['2014-12-01 10:00','2016-01-04 18:20','2016-01-04 18:30',
                            '2016-01-04 18:40','2016-01-04 18:50','2016-01-06 10:00'])
    return pd.DataFrame(dict(vremya=times,position=[0,1,1,1,1,0],open=100.,close=100.,div=0.))


def test_gap_price():
    p = tape()
    p['open'] = [10.,100.,111.,130.,90.,121.]
    p['close'] = [15.,110.,99.,1000.,123.,100.]
    p['div'] = [99.,99.,.01,.02,5.,9.]
    times,values = a.validate_positions(p)
    prefix = -.0005+math.log(110/100)
    prefix += math.log(111/110)+.87*.01
    prefix += math.log(99/111)
    prefix += math.log(130/99)+.87*.02
    assert a.price_term(times,values,1,5)==(0,F(prefix-.0005))


@pytest.mark.parametrize('drop,shift,ok',[(2,0,False),(3,0,True),(None,10,False),(None,0,True)])
def test_clock(drop,shift,ok):
    p = tape()
    if drop is not None:
        p = p.drop(drop)
    p.vremya += pd.Timedelta(minutes=shift)
    term = a.price_term(*a.validate_positions(p),1,len(p)-1)
    assert term==((1,F(-.001)) if ok else None)


def test_cutoffs():
    p = tape()
    p.loc[3,'vremya'] = pd.Timestamp('2016-01-04 19:00')
    assert a.price_term(*a.validate_positions(p.drop(4)),1,4) is None
    p = tape()
    p.loc[1:,'vremya'] -= pd.DateOffset(years=1)
    assert a.price_term(*a.validate_positions(p),1,5) is None
    p.loc[1:,'vremya'] += pd.DateOffset(years=6)
    assert a.price_term(*a.validate_positions(p),1,5)==(11,F(-.001))


def check(p,net=NET,active=ACTIVE,entry=None):
    cells = [set() for _ in range(12)]
    orders = [(entry or p.vremya.iat[1],p.vremya.iat[-1],-.001)]
    changed,observed = a.reconcile(p,orders,net,active,dict(zip(D,range(3))),'X',cells)
    assert observed=={D[0],D[-1]} and cells[1]=={(D[0],'X')}
    return changed


def test_rebuild():
    p = tape()
    p.loc[5,'close'] = 1.
    changed = check(p)
    assert changed=={0:F(-.001),1:0,2:0}
    out = a.limits(NET,ACTIVE,changed)
    assert out==[2,0,0,0,F(-.0005),F(-.00025),F(-.00025)+a.EPS]


@pytest.mark.parametrize('kw',[dict(net=[.001,0.,-.002]),dict(active=[True,False,False]),
                               dict(active=[True,True,True]),dict(net=[-.0005,1e-20,-.0005]),
                               dict(net=[0.1,0.,0.]),dict(entry=pd.Timestamp('2016-01-04 18:30'))])
def test_bad_daily(kw):
    with pytest.raises(ValueError):
        check(tape(),**kw)


@pytest.mark.parametrize('j,k,v',[(0,'position',1),(5,'position',1),(1,'position',.5),
                                  (2,'div',math.inf),(1,'close',0),(0,'open',-5),
                                  (2,'vremya',pd.Timestamp('2016-01-04 18:29:59'))])
def test_bad_tape(j,k,v):
    p = tape()
    p['position'] = p.position.astype(float)
    p.loc[j,k] = v
    with pytest.raises(ValueError):
        check(p)


def test_exact_limits():
    z = F(math.nextafter(.25,math.inf))
    out = a.limits([-.25,0.,-.125],[True,False,True],{0:z,1:0,2:0})
    assert out==[2,0,1,1,F(-.125),F(-.0625),F(-.0625)+a.EPS]
    r = a.limits([0.,-.125,0.,-.125],[True,True,False,True],{1:0,2:0,3:0})
    assert r[-1]==F(-.125)+3*a.EPS
    # Extra digit past binary64 precision must not disappear under accumulation.
    assert a.limits([1.,-2.**-100],[True,True],{})[-1]==-F(1,2**100)
    with pytest.raises(ValueError):
        a.limits([0.],[False],{})


def test_sign():
    x = math.nextafter(-4e-12,-math.inf)
    out = a.limits([0.,0.,-4e-12,x,0.],[True]*5,{1:0,2:0,3:0})
    assert out[:4]==[5,0,0,2]
    assert a.limits([5e-324],[True],{0:F(0)})[:4]==[1,1,1,1]


def test_partitions():
    panel = {(i,i%5) for i in range(20)}
    assert a.partitions([panel]*6)==31
    assert a.partitions([panel]*2+[set()]*4)==16
    assert not a.partitions([panel-{(0,0)}]*6)
    assert not a.partitions([{(i,i%4) for i in range(20)}]*6)


def test_book(monkeypatch):
    x = pd.concat([tape().assign(ticker=t) for t in a.TICKERS],ignore_index=True)
    s = {(0,t):(NET,ACTIVE) for t in a.TICKERS}
    o = {(0,t):[(x.vremya.iat[1],x.vremya.iat[5],-.001)] for t in a.TICKERS}
    with pytest.raises(ValueError,match='raw calendar'):
        a.book(0,x,(D,s,o))
    d = D[::2]
    s = {(0,t):(NET[::2],ACTIVE[::2]) for t in a.TICKERS}
    with pytest.raises(ValueError,match='money'):
        a.book(0,x,(d,s,o))
    monkeypatch.setattr(a,'TARGET',[(0.,-.05)])
    out = a.book(0,x,(d,s,o))
    assert out['cells']==[0,17]+[0]*10 and out['partitions']==[0,0]
    assert out['days']==[0.]*3 and out['dd']==pytest.approx([-.05,-.025,-.025+2e-10],abs=1e-16)
    assert set(out['papers'])==set(a.TICKERS)
    assert json.loads(json.dumps(out))==out


@pytest.fixture(scope='module')
def frames():
    dates = pd.date_range('2015-01-01',periods=1765).strftime('%Y-%m-%d').tolist()
    grid = pd.MultiIndex.from_product([[0,1],a.TICKERS,dates],names=['i','t','d'])
    t = [(i,a.TICKERS[j//800],dates[j%800*2]+'T18:20:00',dates[j%800*2+1]+'T10:00:00',0.)
         for i,n in enumerate((973,844)) for j in range(n)]
    return dict(D=grid.to_frame(index=False).assign(exp=0.,net=0.),T=pd.DataFrame(t,columns=a.PROJECTION['T']))


@pytest.mark.parametrize('key,j,k,v',[('D',0,'exp',1.001),('D',0,'d','2015-01-02'),('T',0,'net',math.nan),
                                     ('T',0,'exit','2015-01-03T10:00:00'),('T',0,'exit','2015-01-01T22:00:00'),
                                     ('T',0,'entry','2015-01-01T18:20:00Z'),('T',0,'entry','2015-01-01T19:00:00')])
def test_bad_grid(frames,key,j,k,v):
    b = frames[key].copy()
    b.loc[j,k] = v
    with pytest.raises(ValueError):
        a.validate({**frames,key:b})


def test_project(monkeypatch,frames):
    blobs = {k+'.parquet':v.to_parquet(index=False) for k,v in frames.items()}
    manifest = {'sha256':{k:a.sha(v) for k,v in blobs.items()}}
    compare = dict(stage='A',status='PASS',author_sha256='M',journals=['J'])
    def reader(path,expected):
        if path.name=='revision_market_compare_01.json':
            assert expected==a.COMPARE
            return json.dumps(compare).encode()
        raw = blobs[path.name]
        assert a.sha(raw)==expected
        return raw
    monkeypatch.setattr(a.verification,'read',reader)
    monkeypatch.setattr(a.verification,'publication',lambda *args:(manifest,'M','J'))
    dates,series,orders = a.load({})
    assert len(dates)==1765 and len(series)==34 and sum(map(len,orders.values()))==1817
    compare['journals'] = ['K']
    with pytest.raises(ValueError,match='binding'):
        a.load({})


@pytest.mark.parametrize('error,status',[(None,'SUCCESS'),(ValueError,'ERROR'),(KeyboardInterrupt,'INTERRUPTED')])
def test_publish(tmp_path,monkeypatch,error,status):
    out = tmp_path/'generated'
    def journal():
        return [json.loads(v) for v in (out/'journal.jsonl').read_text().splitlines()]
    def fake(*args):
        assert [j['status'] for j in journal()]==['START','START']
        return b'generated'
    class Archive:
        ref = True
        def __init__(self,n,hashes):
            assert n==124
        def tables(self,i,prices_only):
            assert prices_only
            if i==1 and error:
                raise error
            return dict(positions=i)
    monkeypatch.setattr(a.verification,'read',fake)
    monkeypatch.setattr(a,'load',fake)
    monkeypatch.setattr(a.archive,'Archive',Archive)
    monkeypatch.setattr(a,'book',lambda i,p,b:i)
    if error:
        with pytest.raises(error):
            a.publish(out)
        assert not (out/'result.json').exists()
    else:
        a.publish(out)
        raw = (out/'result.json').read_bytes()
        assert json.loads(raw)=={'S5':0,'S6':1}
        assert all(j['sha256']==a.sha(raw) for j in journal()[2:])
    assert [(j['i'],j['status']) for j in journal()]==[(0,'START'),(1,'START'),(0,status),(1,status)]
    with pytest.raises(FileExistsError):
        a.publish(out)

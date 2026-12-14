"""Independent D-216 hand cases and sealed artificial REF grids."""
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_hold_bound_check as m
from revision_market_check_reader_fixtures import build

A = '2016-01-02'
X = '2016-01-03'
B = '2016-01-04'


def sample():
    return [(A+'T18:20:00',100.,101.,1,200.),
            (A+'T18:30:00',102.,100.,1,.03),
            (A+'T18:45:00',98.,97.,1,.01),
            (A+'T18:55:00',97.,100.,1,0.),
            (B+'T10:00:00',110.,200.,0,.02)]


def test_order_fee_dividend_gap_and_missing_day():
    daily,spans = m.reconstruct(sample())
    p = -.0005 + math.log(101/100)
    p += math.log(102/101)+.87*.03
    p += math.log(100/102)
    p += math.log(98/100)+.87*.01
    z = p-.0005
    entry,exit_,alt = spans[0]
    assert alt==(1,z)
    assert daily[A]==pytest.approx(.87*.04-.0005,abs=1e-15)
    assert daily[B]==pytest.approx(math.log(1.1)+.87*.02-.0005,abs=1e-15)
    ds = {A:(True,daily[A]),X:(False,0.),B:(True,daily[B])}
    cells = [[] for _ in range(12)]
    adj = m.witness(ds,[(entry,exit_,sum(daily.values()))],sample(),'AFLT',cells)
    assert adj=={A:Fraction(z),X:0,B:0} and cells[1]==[(A,'AFLT')]
    assert m.paper(ds,adj)[:4]==[2,2,2,2]
    mutated = sample()
    mutated[2] = (A+'T18:45:00',98.,333.,1,.01)
    assert m.reconstruct(mutated)[1]==spans


@pytest.mark.parametrize('bad',['late','year','missing','end','censored','lower'])
def test_clock(bad):
    bars = sample()
    if bad=='late':
        bars[0] = (A+'T18:21:00',*bars[0][1:])
    elif bad=='year':
        bars = [(ts.replace('2016','2015'),*data) for ts,*data in bars]
    elif bad=='missing':
        bars.pop(1)
    elif bad=='end':
        bars[2:4] = [(A+'T19:00:00',*bars[2][1:])]
    elif bad=='censored':
        with pytest.raises(ValueError):
            m.reconstruct(bars[:-1])
        return
    else:
        bars[1] = (A+'T18:30:00',102.,99.,1,.03)
    alt = m.reconstruct(bars)[1][0][2]
    assert alt[0]==0 if bad=='lower' else alt is None


@pytest.mark.parametrize('bad',['compensated','active','missing','extra','money','time','count'])
def test_daily_independent(bad):
    daily,spans = m.reconstruct(sample())
    entry,exit_,_ = spans[0]
    ds = {A:(True,daily[A]),X:(False,0.),B:(True,daily[B])}
    trades = [(entry,exit_,sum(daily.values()))]
    if bad=='compensated':
        ds[A] = True,daily[A]-.001
        ds[B] = True,daily[B]+.001
    elif bad=='active':
        ds[B] = False,daily[B]
    elif bad=='missing':
        ds[X] = False,1e-16
    elif bad=='extra':
        ds[X] = True,0.
    elif bad=='money':
        trades = [(entry,exit_,0.)]
    elif bad=='time':
        trades = [(entry,B+'T10:01:00',sum(daily.values()))]
    else:
        trades = []
    with pytest.raises(ValueError):
        m.witness(ds,trades,sample(),'AFLT',[[] for _ in range(12)])


def test_no_starting_zero_and_precision():
    assert m.paper({A:(True,-1.)},{})==[1,0,0,0,0,0,0]
    n = float(2**90)
    ds = {A:(True,n),X:(True,-1.),B:(True,-.25)}
    result = m.paper(ds,{X:Fraction(2),B:Fraction(0)})
    assert result==[3,1,2,2,Fraction(-5,4),Fraction(-1,8),Fraction(-1,8)+m.EPS]
    with pytest.raises(ValueError):
        m.paper({X:(False,0.)},{})


def test_caution_exit_and_empty_date():
    ds = {A:(True,0.),X:(True,-2e-12),B:(True,-3e-12),'outside':(True,0.)}
    assert m.paper(ds,{X:Fraction(0),B:Fraction(0)})[:4]==[4,0,0,2]
    ds = {A:(True,0.),X:(True,-1.),B:(False,0.),'exit':(True,-1.)}
    assert m.paper(ds,{X:Fraction(0),B:Fraction(0),'exit':Fraction(0)})[-1]==-1+3*m.EPS


def test_underflow_and_sign():
    v = float.fromhex('0x1p-1074')
    assert m.paper({A:(True,-v),B:(True,v)},{A:Fraction(2*v),B:Fraction(0)})[:4]==[2,1,2,2]


def test_masks():
    full = [(j%20,j%5) for j in range(20)]
    assert m.partitions([full]*6)==31
    assert m.partitions([full,full,[],[],[],[]])==16
    assert m.partitions([full[:19]]*6)==0
    assert m.partitions([[(j,j%4) for j in range(20)]]*6)==0


@pytest.fixture(scope='module')
def generated():
    dates = pd.date_range('2015-01-01',periods=1765).strftime('%Y-%m-%d').tolist()
    daily,trades,books,ref = [],[],{},[]
    for i,total in enumerate((973,844)):
        positions = []
        dd = Fraction(0)
        for k,t in enumerate(m.NAMES):
            n = total//17 + int(k<(total%17))
            dd -= (2*n-1)*Fraction(.0005)
            positions.append((t,'2014-12-01T18:20:00',1.,1.,0,0.))
            for j,d in enumerate(dates):
                active = j<2*n
                daily.append((i,t,d,float(active),-.0005 if active else 0.))
                y = int(active and j%2==0)
                if y:
                    trades.append((i,t,d+'T18:20:00',dates[j+1]+'T18:20:00',-.001))
                positions.append((t,d+'T18:20:00',1.,1.,y,0.))
        books[i] = pd.DataFrame(positions,columns=m.POS)
        ref.append((0.,float(100*dd/17)))
    return pd.DataFrame(daily,columns=m.COLS['D']),pd.DataFrame(trades,columns=m.COLS['T']),books,ref


@pytest.mark.parametrize('bad',['T count','key','overlap','exit','timing','NaN','exp','D order','D missing'])
def test_panels(generated,bad):
    daily,orders,_,_ = generated
    d,t = daily.copy(),orders.copy()
    if bad=='T count':
        t = t.iloc[1:]
    elif bad=='key':
        t.loc[0,'entry'] = t.loc[1,'entry']
    elif bad=='overlap':
        t.loc[0,'exit'] = t.loc[1,'entry']
    elif bad=='exit':
        t.loc[0,'exit'] = t.loc[0,'entry']
    elif bad=='timing':
        t.loc[0,'entry'] = '2015-01-01T19:00:00'
    elif bad=='NaN':
        d.loc[0,'net'] = float('nan')
    elif bad=='exp':
        d.loc[0,'exp'] = 1.1
    elif bad=='D order':
        d = d.iloc[::-1]
    else:
        d = d.iloc[:-1]
    with pytest.raises(ValueError):
        m.panels(d,t)


@pytest.mark.parametrize('bad',['warm','spacing','duplicate','position','price','div','ticker','date','timezone','calendar'])
def test_raw(generated,bad):
    daily,_,books,_ = generated
    frame = books[0].copy()
    dates = list(daily.d.unique())
    if bad=='warm':
        frame.loc[0,'position'] = 1
    elif bad=='spacing':
        frame.loc[2,'vremya'] = '2015-01-01T18:29:59'
    elif bad=='duplicate':
        frame.loc[2,'vremya'] = frame.loc[1,'vremya']
    elif bad=='position':
        frame.loc[2,'position'] = 2
    elif bad=='price':
        frame.loc[0,'open'] = 0.
    elif bad=='div':
        frame.loc[0,'div'] = float('inf')
    elif bad=='ticker':
        frame.loc[0,'ticker'] = 'OTHER'
    elif bad=='date':
        frame.loc[0,'vremya'] = '2013-01-01T00:00:00'
    elif bad=='timezone':
        frame.vremya = pd.to_datetime(frame.vremya,utc=True)
    else:
        dates = dates[:-1]
    with pytest.raises(ValueError):
        m.raw_grid(frame,dates)


def put(path,data):
    path.write_bytes(data)
    return sha256(data).hexdigest()


def journal(out):
    return [json.loads(row) for row in (out/'journal.jsonl').read_bytes().splitlines()]


@pytest.fixture
def sealed(tmp_path,generated,monkeypatch):
    daily,trades,books,ref = generated
    root = tmp_path.resolve()
    state = root/'docs/plany/diap/state'
    base = state/'revision_market_check_02'
    base.mkdir(parents=True)
    out = state/m.OUTPUT
    monkeypatch.setattr(m,'STATE',state)
    card = state.parent/'kartochki'/'REVISION_HOLD_BOUND.md'
    card.parent.mkdir()
    monkeypatch.setattr(m,'CARD',put(card,b'generated'))
    monkeypatch.setattr(m,'REFERENCE',ref)
    empty = pd.DataFrame({'a':[0]})
    fake = {i:{k:(books[i] if k=='positions' and i<2 else empty)
               for k in m.reader.ALLOWED} for i in range(12)}
    pins = build(root,fake)
    original = m.reader.Reader
    monkeypatch.setattr(m.reader,'Reader',lambda repo,emit:original(repo,emit,pinned=pins))
    path = root/'data/run/diap_c124_independent_01/selected'
    inputs = {str(f.relative_to(root)):sha256(f.read_bytes()).hexdigest()
              for f in [*path.rglob('*.*'),*(state.parent/'krugi').glob('c124*')]}
    hashes = {k+'.parquet':'unread' for k in 'DTFHJLPR'}
    for k,frame in [('D',daily),('T',trades)]:
        obj = pd.concat([frame,frame.iloc[:1].assign(i=2)],ignore_index=True)
        hashes[k+'.parquet'] = put(base/(k+'.parquet'),obj.assign(unused='drop').to_parquet(index=False))
    h = put(base/'manifest.json',m.encode(dict(stage='A',role='independent',
            ids=m.reader.IDS,inputs=inputs,sha256=hashes)))
    events = [dict(unit='run',status='START')]
    for unit in [*m.reader.IDS,'meta124','meta125','meta126','meta128']:
        events.extend(dict(unit=unit,status=status) for status in ('START','SUCCESS'))
    events.append(dict(unit='run',status='SUCCESS',manifest_sha256=h))
    j = put(base/'journal.jsonl',b''.join(map(m.encode,events)))
    pair = state/'revision_market_compare_01.json'
    monkeypatch.setattr(m,'PAIR',put(pair,m.encode(dict(status='PASS',stage='A',
                                                         check_sha256=h,journals=['unused',j]))))
    return base,path,pair,out


def test_full_generated(sealed,monkeypatch,generated):
    base,path,pair,out = sealed
    original = pd.read_parquet
    calls = []

    def intercept(stream,**kwargs):
        assert [(x['status'],x['i']) for x in journal(out)]==[('START',0),('START',1)]
        calls.append(kwargs)
        return original(stream,**kwargs)
    monkeypatch.setattr(pd,'read_parquet',intercept)
    m.run()
    assert calls==[dict(columns=m.COLS[k],filters=[('i','in',[0,1])]) for k in 'DT']+[dict(columns=m.POS)]*2
    rows = journal(out)
    assert [(x['status'],x['i']) for x in rows]==[('START',0),('START',1),('SUCCESS',0),('SUCCESS',1)]
    data = (out/'result.json').read_bytes()
    obj = json.loads(data)
    for i,row in enumerate(rows[2:]):
        assert row['sha256']==sha256(data).hexdigest()
        assert len(row['inputs']['C124'])==8
        result = obj[f'S{i+5}']
        assert result['dd']==[generated[3][i][1]]*3
        assert result['days']==[0.,0.,0.] and result['cells']==[0]*12
        assert sum(p[0] for p in result['papers'].values())==(973,844)[i]*2
    with pytest.raises(FileExistsError):
        m.run()
    assert journal(out)==rows


@pytest.mark.parametrize('bad',['reference','pair','manifest','position','journal','D','T','interrupt'])
def test_seals(sealed,monkeypatch,bad):
    base,path,pair,out = sealed
    if bad=='interrupt':
        def stop(*args,**kwargs):
            raise KeyboardInterrupt
        monkeypatch.setattr(pd,'read_parquet',stop)
    elif bad=='reference':
        monkeypatch.setattr(m,'REFERENCE',[(1.,1.),(1.,1.)])
    else:
        target = dict(pair=pair,manifest=base/'manifest.json',position=path/'book0/positions.parquet',
                      journal=base/'journal.jsonl',D=base/'D.parquet',T=base/'T.parquet')[bad]
        target.write_bytes(target.read_bytes()+b' ')
    with pytest.raises(KeyboardInterrupt if bad=='interrupt' else ValueError):
        m.run()
    status = 'INTERRUPTED' if bad=='interrupt' else 'ERROR'
    assert [(x['status'],x['i']) for x in journal(out)]==[('START',0),('START',1),(status,0),(status,1)]
    assert not (out/'result.json').exists()


def test_family_all_cells_independent_future_choice():
    grid = []
    daily,orders = {},{}
    for t in m.NAMES:
        days = {}
        trades = []
        for year in range(2016,2022):
            for signal in range(2):
                start = f'{year}-0{signal+1}-01'
                end = f'{year}-0{signal+1}-02'
                c = 1. if signal else .995
                rows = [(start+'T18:20:00',1.,1.,1,0.),
                        (start+'T18:30:00',1.,c,1,0.),
                        (start+'T18:40:00',1.1,1.,1,0.),
                        (end+'T10:00:00',1.,1.,0,0.)]
                grid.extend((t,pd.Timestamp(stamp),*data) for stamp,*data in rows)
                days[start] = True,-.0005
                days[end] = True,-.0005
                trades.append((rows[0][0],rows[-1][0],-.001))
        daily[0,t] = days
        orders[0,t] = trades
    result = m.family(0,pd.DataFrame(grid,columns=m.POS),daily,orders)
    assert result['cells']==[17]*12 and result['partitions']==[0,0]
    assert result['days']==[0.,50.,50.]
    assert result['papers']['AFLT'][:4]==[24,0,12,12]
    assert result['papers']['AFLT'][4:]==[float(-23*Fraction(.0005)),-.00025,
                                        float(-Fraction(.00025)+m.EPS)]

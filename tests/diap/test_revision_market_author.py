"""Pure generated books and metadata only."""
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_market_author as a
import revision_counter_author as b
from revision_market_author_io import BASKET,Publish,sha,read,parse,Archive,IDS
from revision_market_author_book import path,frame,bind,panel,funnel

DATES = pd.to_datetime(['2015-01-05 17:40','2015-01-05 18:20','2015-01-06 10:30'])
R = math.log(1.02)+.87*.002-.001


def sample(i):
    old = i<4
    t = BASKET[0]
    rows = []
    timeline = []
    for ticker in BASKET:
        yes = ticker==t
        for k,at in enumerate(DATES):
            price = 100. if k<2 else 102.
            rows.append((ticker,k,at,price,price,price+1 if k!=2 else 500.,99.,100.,.002 if k==2 else 0.,
                         float(yes and k==1),False))
        for k,d in enumerate(DATES.normalize().unique()):
            value = (R+.0005 if k else -.0005) if yes else 0.
            timeline.append((ticker,d,value,(1. if k else .5) if yes else 0.))
    p = frame(rows,'ticker bar vremya open close high low volume div position zapret_div')
    d = frame(timeline,'ticker den net eksp')
    r = frame([(dt,.05) for dt in DATES.normalize().unique()],'date rate')
    t0 = frame([(t,DATES[1],DATES[2],R,1)],'ticker vhod vyhod rezultat barov')
    at = DATES[0]+pd.Timedelta(minutes=10)
    event = frame([(t,at,'ready','S',0)],'ticker signal_time reason source_id bar')
    dec = frame([(t,at,'S','NIGHT','selected',True)],'ticker decision_time source_id route reason selected')
    order = frame([(t,at,'S','NIGHT','filled',1,1)],'ticker decision_time source_id route status bar open_bar')
    ledger = frame([(t,at,'S','NIGHT',j,DATES[j],float(j==1)) for j in (1,2)],
                   'ticker decision_time source_id route bar timestamp x')
    return dict(positions=p,dni=d,rate=r,trades=t0,best5_selected=t0.copy(),events=event,
                decisions=dec,orders=order,ledger=ledger)


def test_all_generated(tmp_path):
    books = {i:sample(i) for i in range(12)}
    out = a.derive(books)
    assert set(out)==set('DFHTJLPR')
    assert len(out['L'])==132 and len(out['P'])==66*9*3
    assert (out['T'].hi<.1).all() and (out['T'].bars==1).all()
    assert out['J'].dd.min()==0.  # No fictitious initial peak.
    assert out['J'].recovery.isna().all()
    p = Publish(tmp_path/'a',[])
    with p.unit('run'):
        p.finish(out,a.KEYS,stage='synthetic')
    assert len(parse((p.path/'manifest.json').read_bytes())['sha256'])==8
    refs = {f'{n}:{s}':True for n in a.ROUNDS for s in ('S5','S6')}
    other = b.derive(out['D'],out['T'],out['F'],{i:v['positions'] for i,v in books.items()},refs)
    assert set(other)==set('USCVWO')
    assert len(other['V'])==(12*5+3)*3
    assert (other['V'].both==1).sum()==36 and not other['V'].out_a.any()
    assert not other['O'].gain.any()
    p = Publish(tmp_path/'b',[])
    with p.unit('run'):
        p.finish(other,b.KEYS,stage='synthetic')


def test_held_only():
    p = sample(0)['positions'].iloc[:3].copy()
    baseline = path(p,1,2)
    p.loc[2,'high'] *= 10.
    assert path(p,1,2)==baseline
    lo = path(p.drop(columns='low'),1,2)
    assert lo[2] is lo[3] is None
    assert baseline[0:2]==(1,1)
    assert baseline[-1]==pytest.approx(R)
    assert path(p.iloc[:2],1,None)[-1]==pytest.approx(-.0005)


def test_funnel():
    books = sample(4)
    _,tapes,_ = bind(books)
    books['ledger'] = books['ledger'].iloc[:0]
    tapes[BASKET[0]]['position'] = 0.
    books['decisions']['selected'] = False
    books['orders'] = books['orders'].iloc[:0]
    row = funnel(4,books,tapes).iloc[0]
    assert row.wait==0 and pd.isna(row['fill']) and row.opportunity=='available'
    tapes = {t:z.iloc[:1] for t,z in tapes.items()}
    row = funnel(4,books,tapes).iloc[0]
    assert row.opportunity=='pending' and pd.isna(row.wait)


def test_sync_and_censor():
    q = frame([(ticker,d,n) for ticker in BASKET for d,n in [('2019-01-01',.5),('2019-01-02',-.1)]],
              't d net')
    x = a.drawdown(2,q)
    assert x.recovery.isna().all()
    np.testing.assert_allclose(x.dd,x.sync)
    assert not x.other.any()
    assert a.pair_stat(np.ones(3),np.ones(3))==(3,0.,None,0)


def test_labels():
    d = pd.date_range('2014-10-01',periods=115)
    p = pd.DataFrame(dict(vremya=d,close=1.,low=1.,high=1.,volume=1.))
    tapes = {t:p for t in BASKET}
    r = a.context(tapes)
    assert (r[['regime','vol','liq']]==0).all().all()
    p.loc[len(d)-1,'close'] = 100.
    assert a.context(tapes).equals(r)


@pytest.mark.parametrize('n,m',[(0,0),(1,1),(50,2),(70,4)])
def test_rank(n,m):
    t = frame([('x',str(i),None,.1,i<m) for i in range(n)],'t entry exit net w5')
    t['entry'] = t.entry.str.zfill(3)
    u,s = b.concentration(0,t)
    assert s.loc[s.p==5,'removed'].iloc[0]==m
    if n:
        t.iloc[0,4] = False
        with pytest.raises(ValueError):
            b.concentration(0,t)


def test_oracle_and_sign():
    p = sample(4)['positions'].iloc[:3].copy()
    p.loc[1,'position'] = 1.
    p.loc[0,'position'] = 1.
    p.loc[2,['div','open']] = [0.,100.]
    t = frame([(BASKET[0],DATES[0].isoformat(),DATES[2].isoformat(),-.001)],'t entry exit net')
    f = frame([(BASKET[0],DATES[0].isoformat(),'filled',0.,0.)],'t entry status wait fill')
    o = b.openings(0,t,f,p)
    assert o['at'].iat[0]==DATES[1].isoformat()
    value = 100.*math.exp(.001)
    p.loc[2,'open'] = value
    sign = math.log(value/100)-.001
    t.loc[0,'net'] = -1.e-13 if sign>=0 else 1.e-13
    with pytest.raises(ValueError,match='sale sign'):
        b.openings(0,t,f,p)


def test_io(tmp_path):
    file = tmp_path/'inside'
    file.write_bytes(b'yes')
    pin = sha(b'yes')
    assert read(tmp_path,'inside',pin)==b'yes'
    with pytest.raises(ValueError):
        read(tmp_path,'inside',sha(b'no'))
    with pytest.raises(ValueError):
        read(tmp_path,'../inside',pin)
    (tmp_path/'link').symlink_to(file)
    with pytest.raises(OSError):
        read(tmp_path,'link',pin)
    p = Publish(tmp_path/'partial',['a','b'])
    with pytest.raises(ValueError):
        with p.unit('run'), p.unit('a'):
            raise ValueError('damage')
    assert [parse(z)['status'] for z in (p.path/'journal.jsonl').read_bytes().splitlines()]==[
        'START','START','ERROR','ERROR','NOT_RUN']
    with pytest.raises(FileExistsError):
        Publish(p.path,[])


@pytest.mark.parametrize('bad',[None,'manifest','source','attempt','provenance','path','dtype','projection'])
def test_synthetic_archive(tmp_path,monkeypatch,bad):
    import revision_market_author_io as api
    monkeypatch.setattr(api,'ROOT',tmp_path)
    prefix = 'data/run/diap_c124_author_01/selected/'
    root = tmp_path/prefix
    root.mkdir(parents=True)
    ref = dict(audit=dict(status='PASS',reference=['PASS','PASS']),sha256={})
    def put(relative,value):
        path = root/relative
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(value)
        ref['sha256'][prefix+relative] = sha(value)
        return sha(value)
    monkeypatch.setattr(api.Archive,'fixed',lambda self,name:api.canonical(ref) if name.endswith('json')
        else b"PINS = {}\n# check_exact=key=='positions' 'dni' 'trades' 'rate' 'best5_selected' 'best5_ranking' 'best5_reduced_days' atol=2e-12")
    prov = dict(round='C124',role='author')
    shared = dict(run_id='fake',provenance_sha256=sha(api.canonical(prov)))
    put('provenance.json',api.canonical(dict(shared,provenance=prov if bad!='provenance' else {})))
    events = []
    for i in [0,1]:
        ident = dict(shared,name=IDS[i],strategy='S'+str(5+i),attempt_id=str(i))
        records = {}
        for k,x in sample(i).items():
            path = f'{i}/{k}.parquet'
            value = x.to_parquet(index=False)
            records[k] = dict(path=path,sha256=put(path,value),rows=len(x),columns=list(x),dtypes=list(map(str,x.dtypes)))
        if i==0 and bad in ('dtype','projection'):
            records['positions']['dtypes'][0] = 'fake'
        if i==0 and bad=='path':
            records['positions']['path'] = '../other'
        path = f'{i}/manifest.json'
        check = put(path,api.canonical(dict(ident,views={'primary':dict(artifacts=records)})))
        events.append(api.canonical(dict(ident,status='START')))
        if bad=='attempt':
            ident['attempt_id'] = 'another'
        events.append(api.canonical(dict(ident,status='SUCCESS',manifest=path,manifest_sha256=check)))
    put('lifecycle.jsonl',b'\n'.join(events))
    if bad=='source':
        (root/'0/positions.parquet').write_bytes(b'changed')
    if bad=='manifest':
        (root/'0/manifest.json').write_bytes(b'changed')
    if bad:
        with pytest.raises(ValueError):
            Archive(124,{}).tables(0,prices_only=bad=='projection')
    else:
        source = Archive(124,{})
        assert source.comparable(source,'S5')
        assert set(source.tables(0))==set(api.TABLES)
        with pytest.raises(ValueError,match='repeated'):
            source.tables(0)


def test_fee_unknown():
    x = frame([('2016-01-01',-.002,.001,2.,.001,-.003)],'d net rf u fee xs')
    summary = b.commissions(0,x)
    assert summary.limit.iloc[0]<0 and pd.isna(summary.limit.iloc[1])


def test_pair_split():
    def mock(net,flag):
        return type('Stub',(),dict(entry='2017-01-01T18:20:00',exit=None,net=net))(),None,[flag]*3
    key = ('ALRS','2017-01-01')
    g = {6:({key:mock(.02,1)},{}),0:({key:mock(.02,0)},{})}
    v,w = b.contrast(6,0,g)
    assert not w
    same = [r for r in v if r[3]=='same']
    assert all(r[7]==0 and r[8]==.02 and r[9:]==(1,0,0) for r in same)


def test_publication_handoff(monkeypatch,tmp_path):
    import revision_market_author_io as api
    class Fake:
        def ref_reasons(self,first,s):
            return ['different_sha_dni'] if s=='S5' else []

        def tables(self,i,prices_only=False):
            return sample(i)

    def generated(pub):
        out = {}
        for n in a.ROUNDS:
            with pub.unit('meta'+str(n)):
                out[n] = Fake()
        return out

    # No real archive handles in these entrypoint tests.
    monkeypatch.setattr(a,'archives',generated)
    monkeypatch.setattr(b,'archives',generated)
    source = tmp_path/'stageA'
    a.run(source)
    metadata = parse((source/'manifest.json').read_bytes())
    assert metadata['ref_reasons']['128:S5']==['different_sha_dni']
    assert not metadata['ref']['128:S5'] and metadata['ref']['128:S6']
    pin = sha((source/'manifest.json').read_bytes())
    proof = tmp_path/'proof'
    payload = api.canonical(dict(check_sha256='0'*64,author_sha256=pin,status='PASS'))
    proof.write_bytes(payload)
    dest = tmp_path/'stageB'
    b.run(dest,source,pin,proof,sha(payload))
    logs = [parse(z) for z in (dest/'journal.jsonl').read_bytes().splitlines()]
    assert len(logs)==2*(1+4+36+12)
    assert logs[-1]['status']=='SUCCESS'
    assert logs[-1]['manifest_sha256']==sha((dest/'manifest.json').read_bytes())
    with pytest.raises(ValueError,match='sha mismatch'):
        b.run(tmp_path/'badProof',source,pin,proof,'0'*64)
    (source/'T.parquet').write_bytes(b'damaged')
    with pytest.raises(ValueError,match='sha mismatch'):
        b.run(tmp_path/'badBook',source,pin,proof,sha(payload))


def test_equal_peak_first_and_recovery():
    days = pd.date_range('2019-01-01',periods=5).strftime('%Y-%m-%d')
    q = frame([('X',d,v) for d,v in zip(days,[0.,0.,-.25,0.,.25])],'t d net')
    r = a.drawdown(9,q).iloc[0]
    assert (r.peak,r.bottom,r.recovery,r.dd)==(days[0],days[2],days[4],-.25)
    p = sample(0)['positions'].iloc[:3].copy()
    p[['high','low','close','open']] = 100.
    p['div'] = 0.
    z = path(p,0,2)
    assert z[7]=='0/zero' and z[6]=='2/post'


def test_identity_and_disjoint():
    p = sample(3)['positions']
    wrong = sample(3)
    wrong['positions'].loc[0,'close'] = -1.
    with pytest.raises(ValueError):
        bind(wrong)
    dt = list(DATES)
    assert not a.overlap([(dt[0],dt[1])],[(dt[1],dt[2])])
    assert a.overlap([(dt[0],dt[2])],[(dt[1],dt[2])])=={'2015-01-05','2015-01-06'}
    p = p.iloc[:3].copy()
    p.loc[1,'volume'] = 0.
    assert path(p,1,2)[0]==1



@pytest.mark.parametrize('day',['2013-12-31','2021-12-31','2015-01-05','2015-01-06 09:00'])
def test_rate_inventory(day):
    m = sample(0)
    m['rate'].loc[2] = [pd.Timestamp(day),.03]
    with pytest.raises(ValueError,match='rate dates'):
        bind(m)


def test_rate_warmup():
    m = sample(0)
    before = bind(m)[0]
    m['rate'].loc[2] = [pd.Timestamp('2014-12-29'),.03]
    warm = bind(m)[0]
    assert before!=warm
    m['rate'].loc[2,'rate'] = .04
    assert bind(m)[0]!=warm


def test_scalar_and_fsum():
    m = sample(0)
    _,tapes,rate = bind(m)
    t = BASKET[0]
    b = tapes[t]
    # Exercise cancellation of large opposite contributions in one session.
    series = b.iloc[[0,1,1,1,1,1,2]].copy().reset_index(drop=True)
    series.loc[1:5,'vremya'] = pd.date_range('2015-01-05 18:00',periods=5,freq='10min')
    series.loc[1:5,'close'] = [87.9,95.3,106.7,99.81,100.1]
    series.loc[1:5,'open'] = [100.,87.9,95.3,106.7,99.81]
    logs = [math.log(c/o) for o,c in zip(series.open[1:6],series.close[1:6])]
    cash = [logs[0]-.0005,*logs[1:]]
    tapes[t] = series
    m['dni'].loc[0,['eksp','net']] = [5/6,math.fsum(cash)]
    m['dni'].loc[1,'net'] = math.log(102./100.1)+.87*.002-.0005
    D,H = panel(0,tapes,rate,m['dni'])
    assert D.b.iat[0]==H.b.iat[0]==math.fsum(logs)
    assert H.net.iat[0]==math.fsum(cash)
    assert D.gn.iat[1]==math.log(102./100.1)


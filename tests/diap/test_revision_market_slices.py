"""Generated fixtures for the registered A summaries only."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_market_slices as s


def panel():
    dates = ['2018-12-28','2018-12-31','2019-01-03']
    stocks = [f'T{k:02d}' for k in range(17)]
    records = {k:[] for k in s.KEYS}
    for t in stocks:
        for index,d in enumerate(dates):
            records['R'].append(dict(t=t,d=d,regime=index-1,vol=None,liq=1))
    for i in range(12):
        for t in stocks:
            live = t=='T00'
            records['J'].append(dict(i=i,t=t,peak=dates[0] if live else None,
                bottom=dates[1] if live else None,recovery=dates[2] if live else None,
                dd=-.001 if live else 0.,sync=0.,other=-.001 if live else 0.))
            for j,d in enumerate(dates):
                used = int(live and j>0)
                c = used*[-0.,-.001,.003][j]
                bar = dict(i=i,t=t,d=d,gn=0.,gi=0.,dv=0.,b=c+.0005*used,
                           u=used,fee=.0005*used,net=c)
                records['D'].append(dict(bar,present=1,exp=used,rf=0.,xs=c,
                                         buy=int(used and j==1),sell=int(used and j==2),
                                         carry=int(used and j==2)))
                if used:
                    records['H'].append(dict(bar,h=3 if j==1 else 0))
        trade = dict(i=i,t=stocks[0],entry=dates[1]+'T18:20:00',exit=dates[2]+'T10:30:00')
        records['T'].append(dict(trade,net=.002,fee=.001,xs=.002,w5=1,bars=2,nights=1,width=1,
            lo=None,hi=None,lo_at=None,hi_at=None,lc=-.001,hc=.002,one=-.001,
            three=None,six=None,evening=-.001,first=.0025))
        records['F'].append(dict(trade,signal=dates[1]+'T17:50:00',route='night',reason='selected',
                                 selected=1,status='filled',opportunity='available',wait=.002,fill=0.))
        for j in range(i+1,12):
            for d in dates[1:]:
                records['L'].append(dict(i=i,j=j,d=d,overlap=1))
            for part in ('R','R1','R2'):
                for field in sorted(['gn','gi','b','dv','fee','net','xs','common','overlap']):
                    records['P'].append(dict(i=i,j=j,part=part,field=field,n=2 if part=='R' else 1))
    return {k:pd.DataFrame(rows) for k,rows in records.items()}


def test_grouping():
    tables = panel()
    book = s.reduce(tables)['0']
    d,t,h,f,j = (book[k] for k in 'DTHFJ')
    assert d['t']['T00']['day_fraction']==.5 and d['t']['T16']['day_fraction'] is None
    assert d['net_t_quarter']['T00/2018-Q4']==-.001
    assert d['net_t_year']['T00/2019']==.003
    assert set(d['stage'])=={'flat','buy','sell'}
    assert d['part']['R2']['dates']==1
    assert d['vol']['NA']['active']==2 and d['liq']['1']['pos']==1
    assert d['year']['2018']['neg']==1 and d['ym']['2018-12']['net']==-.001
    assert d['month']['01']['positive']==.003
    assert h['part_h']['R1/3']['negative']==-.001 and h['h']['0']['net']==.003
    assert f['year_route']['2018/night']['status']=={'filled':1}
    assert t['route']['night']['stats']['minutes'][1]==3850
    assert t['overnight']['1']['K']==0 and t['width']['1']['stats']['lo'][0]==0
    assert t['clock']['18:20']['stats']['one'][0]==1
    assert t['regime']['0']['n']==1 and t['censor']['closed']['n']==1
    assert j['paths']['T00']['fall']==[3,1] and j['paths']['T00']['rebound']==[3,1]
    assert j['hist']==[2,1]+[0]*16 and j['pairs'][0][0]==1
    assert j['phase']['stage']['buy']['net']==-.001


def test_censored():
    b = panel()
    b['J'].loc[b['J'].t=='T00','recovery'] = None
    j = s.dd_report(b['D'].query('i==0').assign(stage='buy'),b['J'].query('i==0'),
                    pd.Index(sorted(b['D'].d.unique())))
    assert j['paths']['T00']['censored'] is True
    assert j['paths']['T00']['rebound'][1]==1
    assert j['paths']['T01']['censored'] is None
    t = b['T'].iloc[:1].copy()
    t['exit'] = None
    x = s.trade_table(t,b['F'].iloc[:1],b['R'])
    assert x.minutes.isna().all() and s.trades(x)['open']==1


def test_zero_and_cost():
    t = panel()['T'].iloc[:1].assign(net=0.,minutes=5,lo_at='0/range')
    out = s.trades(t)
    assert out['lost']==1 and out['lo_at']['kind']=={'range':1}
    f = panel()['F'].iloc[:1].assign(selected=0,status='none',entry=None,exit=None,fill=None)
    assert s.signals(f)['wait'][0]==1 and s.signals(f)['fill'][0]==0


def test_missing_and_ranks():
    assert s.distribution([None,float('nan')])==[0,None,None,None,None]
    assert s.distribution(list(range(10,0,-1)))==[10,5.5,1.,5.,9.]
    assert s.distribution(range(1,12))==[11,6.,2.,6.,10.]
    with pytest.raises(ValueError):
        s.distribution([float('inf')])


@pytest.mark.parametrize('bad',['inv','duplicate','order','future','money','r','factor','join','J','H','stage'])
def test_damage(bad):
    b = panel()
    if bad=='inv':
        b.pop('F')
    if bad=='duplicate':
        b['T'] = pd.concat([b['T'],b['T']])
    if bad=='order':
        b['J'] = b['J'].iloc[::-1]
    if bad=='future':
        b['D'].d = '2022-01-01'
    if bad=='money':
        b['T'].loc[0,'net'] = 1.
    if bad=='r':
        b['R'] = b['R'].iloc[1:]
    if bad=='factor':
        b['R']['regime'] = 2
    if bad=='join':
        b['F'].loc[0,'entry'] = '2018-12-31T18:21:00'
    if bad=='J':
        b['J'].loc[0,'dd'] = -.03
    if bad=='H':
        b['H'].loc[0,'net'] = 1.
    if bad=='stage':
        b['D'].loc[0,'exp'] = 1.
    with pytest.raises(ValueError):
        s.reduce(b)


@pytest.mark.parametrize('ext',['.json','.json.gz'])
def test_no_overwrite(tmp_path,ext):
    p = tmp_path/('result'+ext)
    doc = {'v':[0.,1.234567890123456,None]}
    result = s.save(p,doc)
    raw = p.read_bytes()
    assert result=={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
    assert json.loads(gzip.decompress(raw) if ext.endswith('gz') else raw)==doc
    with pytest.raises(FileExistsError):
        s.save(p,doc)
    assert p.read_bytes()==raw


@pytest.mark.parametrize('bad',['missing','wrong_pair','overlap','sale'])
def test_linkage(bad):
    b = panel()
    if bad=='missing':
        b['P'] = b['P'].iloc[1:]
    if bad=='wrong_pair':
        b['L'].loc[0,'overlap'] = 0
    if bad=='overlap':
        b['L'] = b['L'].iloc[1:]
    if bad=='sale':
        b['T'].loc[0,'exit'] = '2019-01-02T10:30:00'
    with pytest.raises(ValueError):
        s.reduce(b)

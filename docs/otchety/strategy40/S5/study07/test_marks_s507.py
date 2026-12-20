"""Small hand-written ledgers. No readers or simulation routines."""
from dataclasses import replace
from fractions import Fraction as Q
import math
from types import SimpleNamespace
import pytest
import pandas as pd
from candidate.agreement import positions
from s504.prefix import split
from s507.account import accounts
from s507.test_proof_s507 import ledger,P
from s507.test_funding_s507 import setup
from s507.test_calendar_s507 import D,event,stamp
from s507.limits import WEIGHT
from study07.marks import scan,prepare,Trade,goal,maximum,PARTS
from study07.margins import contribution,days,strict_money,groups_at,labels,summary,exchange
from study07.paths import chronology,cash_checks
from study07.geometry import MONEY,WIDE


def example(sold=True):
    data=ledger(sold)
    entries=data['trades'].vhod
    data['requests']['known']=entries-pd.Timedelta('10min')
    data['requests']['exit']=data['trades'].vyhod
    data['requests']['accepted']=True
    data['cash']=pd.DataFrame(dict(ticker=P,vhod=entries,buy=[True,False]))
    proof={}
    tape=split(data['positions'])
    for i,t in enumerate(entries):
        proof[P,t]=SimpleNamespace(exact=sum(map(Q,tape[2*i:2*i+2,6])),static=(),components=i)
    source=(*positions(data),SimpleNamespace(proof=proof),None,None,accounts(data))
    return data,source


@pytest.mark.parametrize('sold',[True,False])
def test_accounting(sold):
    data,source=example(sold)
    results,frames=scan(data,source,'E_A')
    assert set(frames)=={'maxima','targets'}
    values=list(results.values())
    night,day=values
    upper=day.upper['R']
    assert upper['observed']==1 and upper['price'].index==1
    assert (upper['hold'] is None)==sold
    assert upper['x'].amount.x<0 and upper['actual'].amount.rf==0.
    assert upper['upper_x'].sale==sold
    total=frames['targets'].query("part=='R' and axis=='financial'").iloc[0]
    assert total.buys==1 and total.rights==1 and total.net_gap<0
    assert total.net==day.book and total.night_fee==-night.book
    cal=days(results)
    a,one=contribution([night],cal,'R','entry')
    b,two=contribution([day],cal,'R','entry')
    assert 0<a['marginal']<a['rf']
    assert b['marginal']==b['rf']==b['strict']==0
    assert strict_money(results,'R','financial')==a['rf']
    assert a['strict']==1 and a['strict_net']==night.book
    assert one.load>0 and two.load==0 and one.net<0 and two.net<0
    assert len(frames['targets'])==6
    wrong=example(sold)
    wrong[0]['positions'].loc[0,'position']=0.
    with pytest.raises(ValueError):
        scan(*wrong,'E_A')


def test_financial_axis():
    axis=pd.DatetimeIndex(['2018-12-31 11:10','2018-12-31 11:20',
                             '2019-01-03 10:00','2019-01-03 11:10'])
    data=pd.DataFrame(dict(vremya=axis,den=axis.normalize(),open=[100.,102.,94.,96.],
        close=[101.,104.,95.,95.],position=[WEIGHT]*3+[0.],div=[0.,0.,.01,0.]))
    key=P,axis[0]
    entry=Trade(key,False,axis[-1],float(split(data)[:,6].sum()),True,[],{})
    prepare(data,{key:entry},{axis[0].normalize():.0001,axis[2].normalize():.0003})
    assert entry.upper['R']['price'].index==1
    assert entry.upper['R2']['upper_net'].index==1
    assert entry.upper['R1']['upper_net'].index==2
    assert entry.upper['R']['actual'].dividend==.87*WEIGHT*.01
    rights=dict(R=1,R1=1,R2=0)
    x,y,both=[goal([entry],rights,p,'financial') for p in PARTS]
    assert y['upper_net']==0 and y['carry']==1
    assert x['upper_net']+y['upper_net']>both['upper_net']
    assert y['need_gross'] is y['required'] is None
    assert x['net']+y['net']==pytest.approx(both['net'])
    assert goal([entry],rights,'R2','entry')['campaigns']==0
    assert both['upper_gross']>=both['gross']


def test_no_opening_after_purchase():
    day=pd.Timestamp('2018-12-31 11:10')
    key=P,day
    data=pd.DataFrame([dict(vremya=day,den=day.normalize(),open=100.,close=100.,position=WEIGHT,div=1.)])
    entry=Trade(key,False,pd.NaT,-.0005*WEIGHT,True,[],{})
    prepare(data,{key:entry},{day.normalize():.0001})
    assert entry.upper['R']['price'] is None
    rights=dict(R=1,R1=1,R2=0)
    frame=maximum([entry],rights)
    row=frame.query("part=='R' and criterion=='price'").iloc[0]
    assert row.missing==1 and row.available==0 and pd.isna(row.price_sum)
    assert goal([entry],rights,'R','entry')['upper_net']==-.0005*WEIGHT
    assert goal([entry],rights,'R','entry')['held_net']==1


def test_exchange():
    data,src=example()
    live,_=scan(data,src,'E_A')
    empty=({}, {},SimpleNamespace(proof={}),None,None,{})
    audit=dict()
    books=dict()
    amounts=[]
    for a,b in MONEY+WIDE:
        for k in (a,b):
            use=k in ('AJ','E_AJ')
            audit[k]=live if use else {}
            books[k]=src if use else empty
        for p in PARTS:
            p1=summary(audit[a],days(audit[a]),p,'entry')[1]
            p2=summary(audit[b],days(audit[b]),p,'entry')[1]
            x,y=[summary(audit[k],days(audit[k]),p,'financial')[1] for k in (a,b)]
            amounts.append(dict(a=a,b=b,part=p,net=float(x.net-y.net)/17,entry_net=float(p1.net-p2.net)/17,
                fee=float(x.fee-y.fee)/17,gross=0.,xs=float(x.x-y.x)/17))
    sums=pd.DataFrame(amounts)
    tables=exchange(books,audit,sums)
    assert len(tables['exchange'])==246
    assert tables['exchange'].query("a=='A' and b=='AJ' and part=='R'").ratio_exact.tolist()==['1','1']
    assert not tables['margins'].empty
    with pytest.raises(ValueError):
        exchange(books,audit,sums.assign(net=1.))
    with pytest.raises(ValueError,match='nesting'):
        exchange(dict(books,B=src),dict(audit,B=live),sums)


@pytest.mark.parametrize('role',['author','independent'])
def test_reservations(role):
    a,b,c=setup(['BAN','FLAT','EXPIRED','WIN','WIN','PENDING'])
    b['rezultat']=0.
    data=dict(requests=a,trades=b,cash=c)
    frame=cash_checks(data,role)
    assert frame.wanted.sum()==3 and frame.strict.sum()==1
    assert frame.denied.sum()==2 and frame.reserve_denied.sum()==4


@pytest.mark.parametrize('field',['WIN','OPEN'])
@pytest.mark.parametrize('middle',[True,False])
def test_path(field,middle):
    a,t,c=setup([field])
    s=event()
    e=s.f.previous[0]
    t['ves']=WEIGHT
    t['barov']=int(middle)+1
    sold=field=='WIN'
    t['rezultat']=WEIGHT*(math.log(1.1)-.001 if sold else -.0005)
    times=[8]+[14]*int(middle)+[45]*int(sold)
    axis=pd.DataFrame(dict(ticker=P,vremya=[stamp(D,k) for k in times],zapret_div=False,
        open=[100.]+[102.]*int(middle)+[110.]*int(sold)))
    data=dict(requests=a,trades=t,cash=c,positions=axis,best5_selected=t[:0])
    known={(D,P):(s.f,D,P,99.75,stamp(e,47),0)}
    motion={}
    frames=chronology(data,'author',known,'B',motion)
    path=frames['path'].iloc[0]
    assert path.noon_n==int(middle) and path.after_noon_n==int(middle and sold)
    assert pd.isna(path.noon_sum)==(not middle) and path.no7_sum==1
    assert path.holding_n==int(sold)
    assert motion['B',D,P]['r']==2
    assert path.before_sum==pytest.approx(math.log(100/99.75))
    if middle and sold:
        assert path.noon_sum+path.after_noon_sum==pytest.approx(math.log(1.1))


def test_sleeves():
    from study07.overlap import sleeves
    d,source=example()
    live,_=scan(d,source,'E_A')
    books={'E_A':source}
    split={}
    dates=['2018-12-27','2018-12-28','2018-12-31','2019-01-03']
    for b,night in [('A',False),('E_REF',True)]:
        books[b]=({k:v for k,v in source[0].items() if k[2]==night},)
        split[b]=pd.DataFrame(dict(net=0.,rf=0.,sync=False),index=dates)
        for t in live.values():
            if t.night==night:
                for v in t.claims:
                    split[b].loc[str(v.day.date()),'net']+=float(v.booked)/17
    split['E_A']=split['A']+split['E_REF']
    split['E_A']['sync']=False
    split['E_A'].loc['2018-12-31','rf']=-.0002
    clocks={k:pd.DataFrame(dict(part=['R1','R2'],entry_out=[.01,0.],financial_out=[.0,.01])) for k in books}
    by_name,risk=sleeves('A',books,{'E_A':live},split,clocks)
    assert len(by_name)==34 and len(risk)==15
    assert by_name.buys.sum()==2 and by_name.sales.sum()==2
    r=risk.query("part=='R' and scope=='entire'").iloc[0]
    assert r.entry_out==r.financial_out==-.01 and r.rf_gap==-.0002 and r.joint_days==1
    assert r.joint==pytest.approx(r.day+r.night)
    with pytest.raises(ValueError):
        sleeves('A',dict(books,A=({},)),{'E_A':live},split,clocks)


def test_control_gate(monkeypatch):
    from study07 import runner
    from study.measure import CTRL
    looked=[]
    def read(path):
        looked.append(path.name)
        return b'bad'
    monkeypatch.setattr(runner,'checked_bytes',read)
    assert runner.controls('matrix')=={}
    assert not looked
    with pytest.raises(ValueError,match='control signature'):
        runner.controls('positive')
    assert looked==['scores05_cash_02.jsonl']
    monkeypatch.setattr(runner,'digest',lambda r:CTRL['cash'][1])
    with pytest.raises(ValueError,match='control signature'):
        runner.controls('cash')
    assert looked[-1]=='scores05_positive_02.jsonl'


def test_bad_publication_stops_before_unseal(monkeypatch):
    from study07 import source
    from pathlib import Path
    monkeypatch.setattr(source,'checked_bytes',lambda file:b'bad')
    monkeypatch.setattr(source,'freeze',lambda:pytest.fail('early dependency'))
    monkeypatch.setattr(source,'inspect',lambda *args:pytest.fail('early access'))
    with pytest.raises(ValueError,match='publication SHA'):
        source.fixture('matrix','independent')
    with pytest.raises(ValueError,match='scope'):
        source.fixture('R','author')


def test_empty_control_sequence(monkeypatch):
    from study07 import runner
    monkeypatch.setattr(runner,'controls',lambda mode:pytest.fail('control read'))
    with pytest.raises(ValueError):
        runner.run('R','01')
    with pytest.raises(ValueError):
        runner.run('positive','02')

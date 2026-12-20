"""Small signed examples proving support, timing, fee and calendar distinctions."""
import math
import pandas as pd
import pytest
from study.source import require
from study.money import path,path_check,tape
from study.summary import clocks
from study.support import combine,test as evaluate_support
from study.relationships import simultaneous
from candidate.numbers import ranks
from candidate.storage import BASE
from capital05_money import WEIGHT


def test_extremes_after_sale_excluded():
    times = pd.to_datetime(['2018-12-28 11:50','2019-01-03 10:00'])
    b = pd.DataFrame(dict(vremya=times,den=times.normalize(),open=[100.,102.],low=[95.,1.],
                          high=[103.,10000.],close=[101.,3.],position=[WEIGHT,0.],div=[0.,0.]))
    expected = math.log(1.02)-.001
    for marks in (path,path_check):
        n,roll,lo,hi,*other = marks(b,0,1)
        assert n==1 and roll==1
        assert lo==pytest.approx(math.log(.95)-.0005)
        assert hi==pytest.approx(math.log(1.03)-.0005)
        assert other[-1]==pytest.approx(expected)
    for peer in (False,True):
        components = tape(b,peer)
        assert components.net.sum()==pytest.approx(expected*WEIGHT)
        assert components.gn.iat[1]==pytest.approx(math.log(102/101)*WEIGHT)
        assert components.b.iat[1]==0.


@pytest.mark.parametrize('which',['c104_book','c107_independent_book'])
def test_k_and_financial_clocks(which):
    from importlib import import_module
    dates = pd.to_datetime(['2018-12-28','2019-01-03','2019-01-04'])
    start = pd.Series(dates[[0,2]])
    close = pd.Series([dates[1],pd.NaT])
    rows = pd.DataFrame(dict(ticker='AFLT',vhod=start,vyhod=close,rezultat=[.03,.01],trade_id=[0,1]))
    daily = pd.DataFrame(dict(ticker='AFLT',den=dates,net=[-.02,.05,.01]))
    tables = dict(import_module(which).best5_tables(daily,rows),trades=rows,dni=daily)
    metrics = dict(ranks(tables),flow=[{'net':x/17,'x':x/17} for x in (-.02,.06)])
    port = pd.DataFrame(dict(net=daily.net.to_numpy()/17,xs=daily.net.to_numpy()/17,fee=0.,rf=0.,
                             forced=0.,open_day=0.),index=dates.strftime('%Y-%m-%d'))
    campaigns = rows.rename(columns={'vhod':'entry','vyhod':'exit','rezultat':'net'})
    out = clocks(tables,campaigns,metrics,port)
    assert list(out.k)==pytest.approx([0.,.01/17])
    assert list(out.reduced)==pytest.approx([-.02/17,.03/17])
    assert list(out.deducted)==[0,1] and list(out.removed)==[1,0]
    assert list(out.censored)==[0,1] and list(out.rollover)==[1,0]
    tables['best5_reduced_days'].loc[1,'net'] -= .03
    with pytest.raises(ValueError):
        clocks(tables,campaigns,metrics,port)


def entry(night,fill=True):
    when = pd.Timestamp('2016-01-05')+pd.Timedelta(hours=17 if night else 11)
    start = when+pd.Timedelta(minutes=10) if fill else pd.NaT
    stop = when+pd.Timedelta(hours=2) if fill else pd.NaT
    q = dict(ticker='SBER',night=night,known=when,entry=start,exit=stop,
             result='CLOSED' if fill else 'OCCUPIED')
    t = dict(ticker='SBER',vhod=start,vyhod=stop,rezultat=.1 if night else -.04,cena_vhoda=100.)
    return q,t if fill else None


def book(*items):
    return dict(requests=pd.DataFrame([q for q,t in items]),trades=pd.DataFrame([t for q,t in items if t]))


def test_additive_against_two_books():
    kept = dict(A=book(entry(False)),E_REF=book(entry(True)),E_A=book(entry(False),entry(True)))
    changes = combine(kept,'A')
    assert len(changes)==2 and changes.net.abs().sum()==0
    kept['E_A'] = book(entry(False),entry(True,False))
    changes = combine(kept,'A')
    assert changes.loc[changes.night,'net'].iat[0]==pytest.approx(-.1/17)
    assert changes.loc[~changes.night,'net'].iat[0]==0
    kept['E_A'] = book(entry(False))
    with pytest.raises(ValueError,match='opportunity set'):
        combine(kept,'A')


def test_simultaneous_fourth_slot():
    p = pd.DataFrame([dict(ticker='SBER',date='2016-01-05',known=pd.Timestamp('2016-01-05 11:00'),
                       rule='SIMULTANEOUS',t=4,k=4,m=4,structural=True)])
    left = dict(book(),opportunity=p)
    ref = dict(book(entry(False)),opportunity=p.assign(rule='ELIGIBLE'))
    effects = pd.DataFrame([dict(part='R1',year='2016',t='SBER',net=.04,xs=.04)])
    out = evaluate_support({'C':left,'CQ':ref},'','C',effects)
    a = out['support'].iloc[0]
    assert a.status=='INSUFFICIENT' and a.weight==0 and a.no_raw_n==0
    assert a.structural_net==pytest.approx(-.04/17)
    assert out['funnel'].iloc[0].reason=='T4'


def test_half_open_risk():
    a,b,c = pd.to_datetime(['2016-01-05 10:00','2016-01-05 11:00','2016-01-06 00:00'])
    dates = pd.DatetimeIndex([a.normalize(),c])
    assert not simultaneous([(a,b)],[(b,c)],dates)
    assert simultaneous([(a,c)],[(b,c)],dates)=={'2016-01-05'}


def test_synthetic_guard(monkeypatch,tmp_path):
    import study.runner as api
    from candidate.storage import packed
    folder = tmp_path.resolve()
    monkeypatch.setattr(api,'HOME',folder)
    with pytest.raises(FileNotFoundError):
        api.grant('01')
    data = dict(round='S501',mode='R',attempt='01',audit='01',approval='GO',calls=0,
                proof=api.PIN,pair='1'*64,runs={r:'2'*64 for r in api.ROLES},
                witness=dict(num='01',cash='3'*64,positive='4'*64))
    target = folder/'act01.json'
    target.write_bytes(packed(data))
    assert api.grant('01')[0]==data
    for field,bad in [('pair','?'),('runs',{}),('witness',{}),('approval','NO'),('calls',1),
                       ('attempt','02'),('audit','00'),('proof','1'*64),('mode','cash')]:
        target.write_bytes(packed(dict(data,**{field:bad})))
        with pytest.raises(ValueError):
            api.grant('01')

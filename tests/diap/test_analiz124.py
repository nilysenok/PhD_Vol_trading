"""Generated checks for the C124 attribution contract."""
from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from analiz124_author import counts, early_cost, judge, overnight, overnight_effect


def test_support_unit():
    d = pd.Timestamp('2018-12-31')
    assert counts([('T',d),('T',d+pd.Timedelta(hours=1)),('U',d),('U',d+pd.Timedelta(days=1))])==[1,2,1,1]


def test_early_cost_real_dates_and_full_day():
    days = pd.to_datetime(['2018-01-05','2018-01-08','2018-01-09'])
    t = dict(dni=pd.DataFrame(dict(den=days,ticker='A',eksp=[1.,.25,.5],net=[1.,.01,-.002])),
             rate=pd.DataFrame(dict(date=days,rate=.073)))
    start = days[1]+pd.Timedelta(hours=11)
    trades = pd.DataFrame(dict(ticker=['A'],vhod=[start],vyhod=[days[2]],rezultat=[.008]))
    assert early_cost(t,trades,{('A',start)})==pytest.approx(.008-.073/365*(3*.25+.5))


def test_observed_gap_excludes_mark_and_same_date():
    times = pd.to_datetime(['2015-02-02 18:20','2015-02-02 18:40','2015-02-03 10:30'])
    deals = pd.DataFrame(dict(ticker=['A','B','C'],vhod=times[[0,0,0]],
        vyhod=[times[2],times[1],pd.NaT],rezultat=[-.03,0.,.1]))
    keys = overnight(deals)
    assert keys=={('A',times[0])}
    bars = pd.DataFrame(dict(vremya=times,den=times.normalize(),ticker='A',
                             open=[111.,110.,90.],close=[108.,100.,91.]))
    diff = overnight_effect(dict(positions=bars),keys,deals.assign(rezultat=0.),deals)
    assert diff['gained']==pytest.approx(.03)
    assert diff['gap_neg']==pytest.approx(-.10536051565782628)


def protection(k=1.,dd=-1.9,support=20,primary=True):
    books = {'S5-3':dict(tr=50,K=k,X=.2),'REF118-S5':dict(tr=50,K=1.,X=.4),
             'UNCOND-S5':dict(tr=40,K=0.,X=.1)}
    books['CTRL-S5'] = dict(tr=70)
    e = dict(n1=[20,5,20,5],n2=[20,5,support,5])
    m = {'S5-3':dict(primary_screen={'w5':primary},prosadka_pct=dd),
         'REF118-S5':dict(prosadka_pct=-2.)}
    return judge('S5-3',books,e,m)


def test_literal_k_and_dd_tolerance():
    assert protection()['eligible']
    assert not protection(k=1.-1e-14)['eligible']
    assert not protection(dd=-2.+1e-13)['eligible']


def test_inconclusive_is_not_promotion():
    assert protection(support=19)['status']=='INCONCLUSIVE'
    assert not protection(support=19)['eligible']
    assert not protection(primary=False)['eligible']

"""Small fully specified intraday books, no real prices."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules58
from audit import verify_book, sampling
from book import execute, Scenario
from experiment import paired
from k12dev import lot_series, past
from performance import holm, bootstrap


def fixture():
    shape = (122, 17, 54)
    a = np.full(shape, 100.)
    v = np.full(shape, 100000.)
    c = a.copy()
    c[:120, :, 1] = np.where(np.arange(120)[:, None] % 2, 100.1, 99.9)
    c[120:, :2, 1] = 96
    c[120:, :2, 2:5] = 97
    c[120:, :2, 5] = 98
    a[120:, :2, 2:6] = 97
    a[120:, :2, 6] = 99
    v[:, :, 1] += 10
    daily, lot = lot_series(v)
    return SimpleNamespace(days=['one', 'two'], open=a, close=c, volume=v, low=np.minimum(a, c),
                           high=np.maximum(a, c), first=120, present=np.isfinite(a),
                           daily=daily, lot=lot, nbars=np.isfinite(a).sum(2), med={})


def test_price_budget_money_and_oracle():
    p = fixture()
    cfg = Scenario(capital=1_700_000)
    r = rules58.rules(p)['A']
    rows = execute(p, r, cfg)
    assert len(rows) == 4 and (rows['buy'] == 2).all() and (rows['sell'] == 6).all()
    assert (rows['q'] == 1030).all() and (rows['lot'] == 10).all()
    assert (rows['debit'] == 9992998).all() and (rows['credit'] == 10194961).all()
    assert (rows['fee'] == 10093).all() and (rows['net'] == 191870).all()
    sig = {'A'+k: getattr(r,k)[120:] for k in ('signal','accept','target','anchor','shock')}
    sig['Aweight'] = np.ones((2, 17))
    verify_book(p, sig, 'A', rows, cfg, np.full((2, 17), cfg.reserve), (2,28,'target','past'))
    rows['fee'][0] += 1
    with pytest.raises(AssertionError):
        verify_book(p, sig, 'A', rows, cfg, np.full((2, 17), cfg.reserve), (2,28,'target','past'))


def test_causal_mad_units_and_age():
    a = np.arange(10, dtype=float)[:, None]
    a[2:4] = np.nan
    assert np.isnan(past(a, 2, 3)[4, 0])
    assert past(a, 2, 4)[4, 0] == .5
    p = fixture()
    p.volume[120:, :, 3] = 1
    _, lot = lot_series(p.volume)
    assert lot[120, 0] == 10 and lot[121, 0] == 1
    p.close[:120, :, 1] = 100
    assert not rules58.rules(p)['A'].signal[120].any()


def test_receipt_not_future():
    p = fixture()
    r = rules58.rules(p)['A']
    b = execute(p, r, Scenario())
    p.high[120, 0, 2] = p.close[120, 0, 2] = 1000
    p.volume[120, 0, 2] = 1
    p.med = {}
    changed = execute(p, rules58.rules(p)['A'], Scenario())
    assert changed['limit'][0] == b['limit'][0] and changed['q'][0] == b['q'][0]
    assert changed['sell'][0] == b['sell'][0] and changed['over_in'][0]
    p.open[120, 0, 2] = np.nan
    row = execute(p, r, Scenario())[0]
    assert row['status'] == 'no_open' and row['net'] == row['fee'] == 0


def test_rejection_and_exits():
    p = fixture()
    p.high[120, 0, 2] = np.sqrt(9600)
    p.close[120, 1, 2] = 96
    p.close[120, 0, 3:5] = 96
    p.close[120, 1, 3:6] = [95, np.nan, 95]
    b = paired(p, rules58.rules(p), rules58.GROUPS, Scenario())
    assert b['T']['sell'][0] == 2 and b['A']['sell'][0] == 6
    assert b['C']['sell'][0] == 5 and b['C']['sell'][1] == 7
    assert b['B']['status'][1] == 'filter' and b['D']['buy'][1] == 3
    assert (b['T']['q'] == b['A']['q']).all()
    p.close[120, 0, 3:28] = 97
    p.open[120, 0, 28] = np.nan
    assert execute(p, rules58.rules(p)['A'], Scenario())['sell'][0] == 29


def test_sampling():
    x = np.random.default_rng(108).normal(size=135)
    for k in (10, 21, 42):
        r = bootstrap(x, 71, k)
        assert np.allclose([r['lb'],r['p']], sampling(x,71,k))
    assert np.allclose(holm([.09, .01, .05]), [.1,.03,.1])


def test_auction_mask():
    import rules59
    p = fixture()
    p.close[:120, :, 2] += np.where(np.arange(120)[:, None] % 2, .2, -.2)
    p.close[:120, :, 52] = p.close[:120, :, 2]
    p.close[119, 0, 52] = 96
    p.close[120, 0, 0] = 97
    p.close[120, 1, 0] = np.nan
    test = rules59.rules(p)
    assert test['C'].signal[120, 0] and test['C'].accept[120, 0]
    assert not test['B'].signal[120, 0] and test['D'].signal[120, 0]
    assert all(not arm.signal[120, 1] for arm in test.values())
    p.close[120, 0, 52] = 200
    assert rules59.rules(p)['C'].anchor[120, 0] == 96


def test_split():
    import rules60
    import check_signals
    p = fixture()
    p.close[:120,:,2] = p.close[:120,:,1]
    p.open[120,0,3] = p.open[120,1,4] = np.nan
    cfg = Scenario(capital=1_700_000)
    rr = rules60.rules(p)
    books, legs = rules60.trade(p,rr,cfg)
    b = books['C']
    assert list(b['status']) == ['second','first','both','both']
    assert (b['debit']+b['fee']//2 <= cfg.reserve).all()
    assert b['q'][0] == b['q'][1] and b['q'][2] == 2*b['q'][0]
    sig = {'C'+k: getattr(rr['C'],k)[120:] for k in ('signal','accept','target','anchor','shock')}
    sig['Cweight'] = np.ones((2,17))
    check_signals.verify_split(p,sig,b,cfg,np.full((2,17), cfg.reserve),
                               (3,28,'target','split'),legs,verify_book)


def test_path_and_basket():
    from rules61 import rules, outside
    p = fixture()
    x = np.arange(17,dtype=float)[None,:]
    present = np.ones_like(x, dtype=bool)
    assert outside(x,present)[0,0] == 8.5
    present[0,12:] = False
    assert np.isnan(outside(x,present)[0,0])
    p.close[:120,:,4] = p.close[:120,:,1]
    p.open[120,:2,4] = 100
    p.close[120,0,4:7] = [95,94,93.9]
    p.low[120,1,1:4] = 96
    p.close[120,1,4:7] = [95,95.5,96]
    rr = rules(p)
    assert rr['A'].accept[120,0] and not rr['B'].accept[120,0]
    assert rr['B'].accept[120,1] and not rr['A'].accept[120,1]
    assert rr['C'].accept[120,0] and rr['C'].accept[120,1]
    p.close[120,2:,6] = 97
    assert not rules(p)['C'].accept[120,0]


def test_phase_randomization():
    import rules62
    p=fixture()
    rr=rules62.rules(p)
    assert [(rr[k].entry,rr[k].end) for k in 'ABC'] == [(20,26),(3,9),(44,50)]
    a=execute(p,rules58.rules(p)['A'],Scenario())
    b=rules62.placebo(a,np.array([-1,1]))
    assert (b['q']==a['q']).all() and (b['fee']==a['fee']).all()
    assert (b['net'][:2]==a['net'][:2]-2*a['gross'][:2]).all()
    assert np.array_equal(a[2:],b[2:])


def test_yesterday():
    from rules63 import refs
    p=fixture()
    p.eod=p.close[:,:,53].copy()
    p.eod[119,0]=89
    p.close[119,0,47:53]=[80,90,90,91,100,100]
    p.volume[119,0,1:6]=np.nan
    before=refs(p)
    assert before['D'][120,0]==89 and before['A'][120,0]==100
    assert before['B'][120,0]==90.5 and np.isnan(before['C'][120,0])
    p.close[120,1,:]=1
    assert refs(p)['C'][120,1]==before['C'][120,1]


def test_relative_turnover():
    from rules64 import rules
    p=fixture()
    p.close[:120,:,3]=p.close[:120,:,1]
    p.close[120,:2,1:4]=[99,98,97]
    p.low[120,:2,1:4]=[99,98,97]
    p.volume[120,0,1:4]=[400000,300000,200000]
    p.volume[120,1,1:4]=[30000,40000,50000]
    r=rules(p)
    assert r['A'].accept[120,0] and r['C'].accept[120,0]
    assert r['B'].accept[120,1] and not r['C'].accept[120,1]
    p.volume[120,0,4:]=1
    assert rules(p)['A'].accept[120,0]


def test_season_cutoff():
    import pandas as pd
    from rules65 import estimate
    days = pd.date_range('2016-01-01', periods=400)
    records = pd.DataFrame(dict(record_date=days[[0,390]], ticker=['AFLT','AFLT'], dps_rub=[2.,99.]))
    y=estimate(days,records)
    assert np.all(y[344:387,0]==2) and y.sum()==86


def test_sides_and_cost():
    import rules66
    p=fixture()
    p.close[:120,:,2]=p.close[:120,:,1]
    p.close[120,:6,2]=103
    p.close[120,6:13,2]=97
    p.open[120,:,3]=100
    p.open[120,:,9]=99
    cfg=Scenario(capital=1_700_000)
    r=rules66.rules(p)
    b=paired(p,r,rules66.GROUPS,cfg)
    assert (b['B']['net']>0).all() and (b['A']['net'][:7]<0).all()
    assert b['C']['q'][0] < b['B']['q'][0]
    assert b['A']['q'][0] < b['U']['q'][0]
    assert b['B']['fee'][0] > b['U']['fee'][0]
    assert len(b['Z'])==0


def test_market_lag():
    from rules67 import rules
    p=fixture()
    p.market=np.full((len(p.open),54,4),100.)
    p.market[:,2,3]=110
    p.market[:,3,3]=115
    r=rules(p)
    assert np.isclose(r['C'].shock[120,0]-r['A'].shock[120,0],np.log(115/110))
    p.market[120,1,:]=np.nan
    assert np.isnan(rules(p)['D'].shock[120,0])


def test_sector():
    import rules68
    from k12dev import NAMES
    p=fixture()
    p.close[:,:,2]=p.close[:,:,1]
    j=NAMES.index('SBER')
    prices=rules68.scores(p)
    before=prices[2][:,j].copy()
    p.close[:,j,2]=900.
    after=rules68.scores(p)
    assert np.array_equal(before,after[2][:,j])
    assert np.array_equal(prices[3][:,j],after[3][:,j])
    assert np.isnan(rules68.rules(p)['A'].shock[:,0]).all()


def test_groups():
    from rules69 import IDS,rules,GROUPS
    p=fixture()
    p.market=np.full((len(p.open),54,4),100.)
    p.close[:120,IDS[0],2]=p.close[:120,0,1]
    p.close[120,IDS[:3],2]=92
    r=rules(p)
    assert r['L'].accept[120].sum()==3 and r['C'].signal[120].sum()==6
    b=paired(p,r,GROUPS,Scenario())
    assert (b['C']['side']==1).sum()>=3 and (b['C']['side']==-1).sum()>=3


def test_past_beta():
    from rules70 import scores
    x=np.arange(63,dtype=float)[:,None]
    m=np.ones(63)
    a=scores(x,m)
    assert a['C'][60,0]==57 and a['B'][60,0]==60
    assert a['A'][60,0]==30.5
    x[61]=10000
    assert scores(x,m)['C'][60,0]==57


def test_market_path():
    import rules71
    p=fixture()
    p.market=np.full((122,54,4),100.)
    p.market[:120,3,3]=p.close[:120,0,1]
    p.market[120,1,3]=99
    assert rules71.rules(p)['B'].accept[120,0]
    p.market[120,3,3]=99
    assert rules71.rules(p)['A'].accept[120,0]
    assert not rules71.rules(p)['B'].accept[120,0]
    p.market[120,3,3]=98
    assert not rules71.rules(p)['A'].accept[120,0]


def test_pair_legs():
    from rules72 import IDS,rules
    p=fixture()
    p.market=np.full((122,54,4),100.)
    p.market[:,2,3]=101
    for j in IDS:
        p.close[:120,j,2]=p.close[:120,0,1]
    p.close[120,IDS[0],2]=95
    r=rules(p)
    assert r['D'].accept[120,IDS[0]]
    assert list(np.flatnonzero(r['A'].accept[120]))==sorted(IDS[:2])
    assert np.isclose(r['C'].weight[120,IDS[3:]].sum(),1)
    p.close[120,IDS[3],2]=90
    r=rules(p)
    assert r['D'].accept[120,IDS[3]]
    assert np.isclose(r['C'].weight[120,IDS[:3]].sum(),1)


def test_moving_reference():
    from rules73 import rules
    p=fixture()
    p.market=np.full((122,54,4),100.)
    p.close[:120,:,2]=p.close[:120,:,1]
    p.market[120,4:6,3]=[98,96]
    p.close[120,0,4:7]=[97,97,99]
    r=rules(p)
    times=lambda:[execute(p,r[k],Scenario())['sell'][0] for k in 'ABCD']
    assert times()==[7,5,6,9]
    p.market[120,4,3]=np.nan
    assert times()==[7,6,6,9]


def test_path_forms():
    import rules74
    p=fixture()
    p.close[:120,:,5]=p.close[:120,:,1]
    p.close[120,:3,1:6]=[[94,95,96,96,97],[99,98,97,96,96.1],[96,97,96.5,95,94]]
    r=rules74.rules(p)
    assert np.array_equal(np.stack([r[k].accept[120,:3] for k in 'ABC']),np.eye(3))


def test_midday_signal():
    from rules75 import rules
    p=fixture()
    p.market=np.full((122,54,4),100.)
    p.close[:120,:,6]=p.close[:120,:,1]
    p.close[:120,:,18]=p.close[:120,:,1]
    p.close[120,0,6]=96
    p.close[120,0,18]=95
    p.close[120,0,12]=102
    r=rules(p)
    assert all(r[k].accept[120,0] for k in 'ABC')
    p.close[120,0,12]=92
    assert not rules(p)['B'].accept[120,0]


def test_exact_equalities():
    from performance import money_bootstrap
    v=np.zeros(146,dtype=np.int64)
    v[[5,37,84,108]]=[1523,-118,1221,522]
    for k in (10,21,42):
        r=money_bootstrap(v,0.,70,k,10000000)
        lb,p=sampling(v,70,k)
        assert r['p']==p and r['lb']==lb/100000


def test_marked_night():
    import rules76
    from book import matrices
    p=fixture()
    p.market=np.full((122,54,4),100.)
    p.close[:120,:,42]=p.close[:120,:,1]
    p.close[120,0,42]=96
    p.close[120,0,49]=97
    p.close[120,0,53]=95
    p.open[121,0,8]=102
    r=rules76.rules(p)
    assert r['C'].accept[121,0] and not r['C'].signal[120,0]
    b=execute(p,r['A'],Scenario())
    assert b['sell'][0]==62 and b['mark'][0]==95
    m=matrices(p,b,Scenario())
    assert m['net'][0,0]<0 and m['net'][1,0]>0
    assert m['net'].sum()==b['net'].sum() and m['active'].sum()==2


def test_repost():
    from rules77 import rules
    p=fixture()
    p.close[:120,:,2]=p.close[:120,:,1]
    p.close[120,0,3]=96.5
    rr=rules(p)
    p.low[120,0,4]=rr['A'].anchor[120,0]
    p.low[120,0,5]=96.7
    a=execute(p,rr['A'],Scenario())[0]
    assert a['buy']==5 and a['o']==.999*97 and a['route']=='limit2'
    assert execute(p,rr['N'],Scenario())[0]['buy']==6
    p.volume[120,0,4]=1
    assert execute(p,rr['C'],Scenario())[0]['status']=='withdrawn'
    p.present[120,0,5]=False
    assert execute(p,rr['A'],Scenario())[0]['status']=='no_open'


def test_price_change_same_lot():
    from book import matrices
    from performance import contrast
    p=fixture()
    p.split=1
    cfg=Scenario()
    b=execute(p,rules58.rules(p)['A'],cfg)
    x=matrices(p,b,cfg)
    b['o']+=.01
    y=matrices(p,b,cfg)
    assert contrast(p,x,y,cfg,0,False)['different']==[2,2]


def test_cash_gate():
    from rules78 import surplus
    a,b,c=surplus(101,100,np.array([10000.,10000000.]))
    assert a and b and not c[0] and c[1]
    a,b,c=surplus(100.26,100,10000000.)
    assert not a and b and not c

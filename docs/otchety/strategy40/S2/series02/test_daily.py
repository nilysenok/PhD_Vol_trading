"""No look-ahead on a synthetic market panel."""
import numpy as np
from test_book import fixture
from series02 import rules98,verify


def daily_fixture():
    p=fixture()
    p.market=np.full((122,54,4),100.)
    p.close[:,:,51]=np.random.default_rng(98).uniform(99,101,(122,17))
    p.close[119,0,51]=70
    return p


def test_observation_day_and_open():
    p=daily_fixture()
    r=rules98.rules(p)
    assert all(a.signal[120,0] for a in r.values())
    p.close[120,0,51]=150
    p.open[120,0,1]=200
    after=rules98.rules(p)
    h=verify.history(p)
    for k in r:
        assert np.array_equal(r[k].signal[120],after[k].signal[120])
        assert np.array_equal(h[k][119:-1],after[k].signal[120:])
    p.market[118,51,3]=np.nan
    assert not rules98.rules(p)['D'].signal[120].any()


def test_early_split():
    from series02 import rules99
    from book import Scenario
    p=daily_fixture()
    rules=rules99.rules(p)
    b,legs=rules99.trade(p,rules,Scenario())
    assert (legs[0]['buy']==1).all() and (legs[1]['buy']==2).all()
    assert np.array_equal(legs[0]['q']+legs[1]['q'],b['C']['q'])
    assert (b['D']['buy']==3).all()


def test_day_trading_cost():
    from series02.rules100 import cash
    from book import Scenario
    x,y=[dict(o=a,x=b) for a,b in [(100,99),(99,101)]]
    q=100
    after=lambda r:cash(q,r,Scenario())[0]
    assert after(x)+after(y)<after(dict(o=100,x=101))


def test_sources_disjoint():
    from series02.rules101 import split
    groups=split(np.array([-1,-1,.5]),np.array([0,-.1,.7]),np.ones(3))
    assert np.array_equal([groups[k] for k in 'ABC'],np.eye(3,dtype=bool))


def test_run_expiry():
    from series02.rules102 import episodes
    ok=np.ones((20,1),bool)
    low=~ok
    low[[7,8,11,12,13,16,17]]=True
    ok[15]=False
    masks=episodes(ok,low,np.ones_like(ok))
    assert np.flatnonzero(masks['A']).tolist()==[7,11]
    assert np.flatnonzero(masks['B']).tolist()==[11]
    assert np.flatnonzero(masks['C']).tolist()==[8,12]


def test_mark_after_gap():
    from series02.rules103 import band
    x=np.arange(102.)[:,None]
    x[50]=np.nan
    t,s=band(x)
    assert s[50]>0 and s[101]>0 and np.isnan(s[51:101]).all()


def test_long_history():
    from series02.rules104 import mean200
    x=np.arange(223.)[:,None]
    x[200:]=np.nan
    a=mean200(x)
    assert a[200]==a[220]==99.5 and np.isnan(a[221])


def test_turnover_observation():
    from series02.rules105 import rules
    p=daily_fixture()
    p.volume[119,0,46:52]*=3
    assert rules(p)['A'].accept[120,0]
    p.present[119,0,46]=False
    assert not rules(p)['D'].signal[120,0]


def test_auction_breadth():
    from series02.rules106 import rules
    p=daily_fixture()
    p.close[120,:,0]=60
    r=rules(p)
    assert r['B'].accept[120,0] and not r['C'].accept[120,0]
    p.close[120,10:,0]=np.nan
    assert not rules(p)['D'].signal[120,0]


def test_mark_and_reopen():
    from series02.rules107 import rules,starts
    from book import Scenario,matrices,execute
    e=np.ones((7,1),bool)
    assert np.flatnonzero(starts(e,1)).tolist()==[1,3,5]
    p=daily_fixture()
    p.open[121,0,8]=120
    cfg=Scenario()
    r=rules(p)
    a=execute(p,r['A'],cfg)
    c=execute(p,r['C'],cfg)
    assert list(c[c['j']==0]['sell'])==[43,8]
    arr=matrices(p,a,cfg)
    assert arr['active'][:,0].all() and arr['net'][1,0]>0
    assert a['net'].sum()==arr['net'].sum()


def test_stopping_boundary():
    from series02.rules108 import hit
    v=np.full((1,3,54),50.)
    v[0,0,[2,42]]=100
    v[0,1,[3,5]]=100
    v[0,2,41]=100
    assert hit(v,np.full((1,3),100.)).tolist()==[[0,4,42]]


def test_supplement_if_filled():
    from series02.rules109 import trade,rules
    from book import Scenario
    p=daily_fixture()
    r=rules(p)
    r['A'].anchor[120,0]=1
    b,(a,v)=trade(p,r,Scenario())
    assert v['q'][v['j']==0][0]>0
    assert np.array_equal(b['C']['q'],a['q']+v['q'])
    p.open[120,0,1]=np.nan
    b,(a,v)=trade(p,r,Scenario())
    assert not v['q'][v['j']==0][0]


def test_calendar_window():
    import pandas as pd
    from rules65 import estimate
    from k12dev import NAMES
    days=pd.date_range('2015-03-01',periods=388)
    rows=pd.DataFrame([dict(ticker=NAMES[0],record_date=days[0],dps_rub=1.)])
    assert np.flatnonzero(estimate(days,rows)[:,0]).tolist()==list(range(344,387))


def test_auction_lock():
    from series02.rules111 import rules
    p=daily_fixture()
    p.close[:,:,0]=np.random.default_rng(111).uniform(99,101,(122,17))
    p.close[120,0,0]=50
    assert rules(p)['A'].signal[120,0]
    p.close[119,0,10:17]=np.nan
    assert not rules(p)['A'].signal[120,0]


def test_yesterday_range():
    from series02.rules112 import yesterday
    p=daily_fixture()
    p.low[119,0,1]=50
    p.high[119,0,3]=150
    assert yesterday(p)[120,0]==np.log(3)
    p.present[119,0,22:29]=False
    assert np.isnan(yesterday(p)[120,0])


def test_peers_exclusion():
    from series02.rules113 import peers
    from k12dev import NAMES
    j=NAMES.index('SBER')
    x=np.zeros((1,17))
    x[0,j]=100
    a,b=peers(x)
    assert a[0,j]==b[0,j]==0 and b[0,NAMES.index('VTBR')]==100


def test_gap_prior_state():
    from series02.rules114 import rules
    p=daily_fixture()
    p.close[:,:,0]=np.random.default_rng(114).uniform(99,101,(122,17))
    p.close[120,0,0]=50
    r=rules(p)
    assert r['A'].accept[120,0] and not r['B'].accept[120,0]
    assert not r['C'].accept[120,0]


def test_gap_reserve_after_close():
    from series02.rules115 import rules
    p=daily_fixture()
    p.close[:,:,0]=np.random.default_rng(115).uniform(99,101,(122,17))
    p.close[120,0,0]=50
    p.close[120,0,1]=55
    r=rules(p)
    assert r['A'].accept[120,0] and r['B'].accept[120,0] and not r['C'].accept[120,0]
    p.open[120,0,2]=75
    assert rules(p)['B'].accept[120,0]


def test_auction_cap_fixed():
    from series02.rules116 import rules,trade
    from book import Scenario
    p=daily_fixture()
    p.close[:,:,0]=np.random.default_rng(116).uniform(99,101,(122,17))
    p.close[120,0,0]=50
    p.close[120,0,1]=45
    p.volume[120,0,0]=100.
    r=rules(p)
    b,(a,v)=trade(p,r,Scenario())
    assert b['A']['limit'][0]==100000
    assert a['limit'][0]<v['limit'][0]


def test_offer_has_to_trade_through():
    from book import exit_slot,Scenario,Rule
    p=daily_fixture()
    a=p.close[:,:,0]
    r=Rule(a,a,a,a,a,a,a,2,10,'offer')
    p.high[120,0,2]=150
    p.high[120,0,3:10]=100
    assert exit_slot(p,120,0,r,2,Scenario())[0]==10
    p.high[120,0,4]=101
    assert exit_slot(p,120,0,r,2,Scenario())==(4,'offer',100)


def test_deep_extension():
    from series02.rules118 import rules
    p=daily_fixture()
    p.close[:,:,0]=np.random.default_rng(118).uniform(99,101,(122,17))
    p.close[120,0,0]=50
    p.close[120,0,1]=45
    r=rules(p)
    assert r['C'].signal[120,0]
    assert np.isinf(r['C'].target[120,0]) and np.isfinite(r['T'].target[120,0])


def test_gap_priority_ties():
    from series02.rules119 import schedule
    g=np.array([[-1,-1,-5,-9,-1.]])
    assert schedule(g,g!=-9).tolist()==[[True,False,False,False,True]]


def test_morning_before_late():
    from series02.rules120 import rules
    p=daily_fixture()
    p.close[:,:,0]=np.random.default_rng(120).uniform(99,101,(122,17))
    p.close[120,0,0]=50
    p.close[120,0,1]=45
    p.close[120,0,36]=48
    r=rules(p)
    assert r['D'].signal[120,0] and r['C'].signal[120,0]
    p.close[120,0,36]=55
    r=rules(p)
    assert r['D'].signal[120,0] and not r['C'].signal[120,0]


def test_calendar_distance():
    import pandas as pd
    from series02.rules121 import distance
    assert list(distance(pd.to_datetime(['2019-01-11','2019-01-14','2019-01-15'])))==[0,3,1]


def test_no_cross_gap():
    from series02.rules122 import rules
    p=daily_fixture()
    p.close[:,:,0]=np.random.default_rng(122).uniform(99,101,(122,17))
    p.close[120,0,0]=50
    p.close[120,0,1]=45
    p.close[119,0,51]=np.nan
    r=rules(p)
    assert not r['D'].signal[120,0] and p.counts['missing']==1


def test_three_sessions():
    from series02.rules123 import change,refer
    from k12dev import NAMES
    y=np.full((5,17),1.)
    y[1,0]=np.nan
    assert np.isnan(change(y)[4,0])
    x=change(np.ones_like(y))
    j=NAMES.index('SBER')
    y[:,j]=100
    assert (refer(x,y)[3][:,j]!=j).all()


def test_other_groups():
    from series02.rules124 import groups
    from k12dev import NAMES
    x=np.ones((1,17))
    x[0,NAMES.index('SBER')]=-2
    ok,h=groups(x)
    assert h[0,NAMES.index('VTBR')] and not h[0,NAMES.index('LKOH')]
    x[0,NAMES.index('SBER')]=np.nan
    assert not groups(x)[0][0,0]


def test_wait_for_seen_volume():
    from series02.rules125 import rules
    from limit_order import route
    p=daily_fixture()
    r=rules(p)
    p.close[120,0,1]=80
    p.volume[120,0,1:4]=1
    p.low[120,0,5]=65
    assert route(p,120,0,1,r['C'],1000)==(5,70,True,'limit2')
    assert route(p,120,0,1,r['B'],1000)[-1]=='expired'


def test_unique_union():
    from series02.rules126 import rules
    p=daily_fixture()
    p.close[:,:,0]=np.random.default_rng(126).uniform(99,101,(122,17))
    p.close[120,0,0]=50
    p.close[120,0,1]=45
    r=rules(p)
    assert r['C'].accept[120,0]
    assert np.array_equal(sum(r[k].accept.astype(int) for k in 'ABC'),r['D'].accept)


def test_sell_before_replace():
    from series02.rules127 import rules,trade
    from book import Scenario
    p=daily_fixture()
    p.close[:,:,0]=np.random.default_rng(127).uniform(99,101,(122,17))
    p.close[120,0,0]=50
    p.close[120,0,1]=45
    b,v=trade(p,rules(p),Scenario())
    assert v['B'][1]['sell'][0]==3 and v['B'][2]['buy'][0]==5
    assert v['C'][1]['sell'][0]==10 and v['C'][2]['buy'][0]==12
    assert v['B'][2]['debit'][0]<v['B'][1]['credit'][0]
    assert b['B']['net'][0]==sum(t['net'][0] for t in v['B'])


def test_summed_buy_and_weight():
    from series02.rules128 import rules,trade
    from book import Scenario
    p=daily_fixture()
    p.close[:,:,0]=np.random.default_rng(128).uniform(99,101,(122,17))
    p.close[120,0,0]=50
    p.close[120,0,1]=45
    r=rules(p)
    for v in r.values():
        assert v.weight[120,0]+v.anchor[120,0]==1
    b,v=trade(p,r,Scenario())
    assert b['A']['sell'][0]==25 and b['B']['sell'][0]==10
    assert v['C'][1]['q'][0]<v['D'][1]['q'][0]


def test_conditional_transfer():
    from series02.rules129 import rules
    p=daily_fixture()
    p.close[:,:,0]=np.random.default_rng(129).uniform(99,101,(122,17))
    r=rules(p)
    assert r['C'].weight[120,0]==8/23 and r['D'].weight[120,0]==1
    p.close[120,0,0]=50
    p.close[120,0,1]=45
    r=rules(p)
    assert r['C'].weight[120,0]==0 and r['B'].weight[120,0]==1


def test_split_carry_sale():
    from series02.rules130 import rules,trade
    from book import Scenario
    p=daily_fixture()
    p.volume[121,0,6]=1
    b,v=trade(p,rules(p),Scenario())
    assert v['B'][0]['sell'][0]==60
    assert v['C'][1]['sell'][0]==64
    for k in b:
        assert b[k]['next_net'][0]==sum(t['next_net'][0] for t in v[k])


def test_held_group():
    from series02.rules131 import groups
    from k12dev import NAMES
    y=np.zeros((2,17),bool)
    y[0,NAMES.index('SBER')]=1
    assert groups(y)[0,NAMES.index('VTBR')]
    assert groups(y).sum()==2


def test_long_gap_reset():
    from series02.rules132 import ready
    g=np.ones((44,1))
    v=np.ones(44)
    v[21]=4
    h=ready(g,v)[:,0]
    assert h[20] and not h[21:41].any() and h[41]


def test_breadth_boundary():
    from series02.rules133 import breadth
    y=np.ones((2,12))
    y[0,:8]=-1
    y[1,:2]=np.nan
    ok,mid,quiet=breadth(y)
    assert mid[0] and not quiet[0] and not ok[1]


def test_streak_uses_only_history():
    from series02.rules134 import streak
    x=np.array([1.,-1.,-1.,1.,np.nan,1.])[:,None]
    n=streak(x)
    assert n[3]==2 and n[4]==0 and np.isnan(n[5])


def test_full_history_for_balance():
    from series02.rules134 import rules
    p=daily_fixture()
    rules(p)
    assert len(p.delta['A'])==len(p.close)


def test_priority_known():
    from series02.rules135 import one
    e=np.array([[False,True,True],[False,False,False]])
    score=np.array([[.2,.9,.3],[.3,.4,.5]])
    assert one(e,score).tolist()==[[False,False,True],[False,False,False]]


def test_capacity_split():
    from series02.rules136 import rules,trade
    from book import Scenario
    p=daily_fixture()
    p.close[:,:,0]=np.random.default_rng(136).uniform(99,101,(122,17))
    p.close[120,0,0]=50
    p.close[120,0,1]=45
    b,v=trade(p,rules(p),Scenario())
    assert b['A']['q'][0]==0 and b['D']['q'][0]>0
    assert v['C'][1]['buy'][0]==2 and v['C'][2]['buy'][0]==3


def test_two_clock_lock():
    from series02.rules137 import rules
    p=daily_fixture()
    p.close[:,:,0]=np.random.default_rng(137).uniform(99,101,(122,17))
    p.close[120:,0,0]=50
    p.close[120:,0,1]=45
    r=rules(p)
    assert r['A'].signal[120,0] and r['B'].signal[121,0]
    assert r['C'].signal[120,0] and not r['C'].signal[121,0]
    assert not r['C'].anchor[120,0]

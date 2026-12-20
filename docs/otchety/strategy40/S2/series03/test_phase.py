import numpy as np
from test_book import fixture
from book import Scenario,execute,matrices
from series03 import rules138,verify


def example():
    p=fixture()
    p.market=np.full((122,54,4),100.)
    p.close[:,:,45]=np.random.default_rng(138).uniform(99,101,(122,17))
    p.close[120,0,45]=70.
    return p


def test_episode_and_first_night():
    p=example()
    rules=rules138.rules(p)
    after={k+f:getattr(u,f)[120:] for k,u in rules.items()
           for f in ('signal','accept','scale','shock','reference','target')}
    after.update({k+'weight':np.ones_like(v.signal[120:]) for k,v in rules.items()})
    verify.verify138(p,after)
    p.close[120,:,46:]=60
    p.open[121,:,8]=140
    cfg=Scenario()
    for k,r in rules138.rules(p).items():
        assert r.signal[120,0] and not r.signal[-1].any()
        assert np.array_equal(r.signal,rules[k].signal)
        b=execute(p,r,cfg)
        assert b[0]['buy']==46 and b[0]['sell']==(62 if k in 'ABC' else 49)
        cash=matrices(p,b,cfg)['net']
        assert cash.sum()==b['net'].sum()
        if k in 'ABC':
            assert cash[0,0]<0 and cash[1,0]>0


def test_await_next_open():
    from series03.rules139 import rules,compare
    p=example()
    a=rules(p)
    cfg=Scenario()
    x,y=[execute(p,a[t],cfg) for t in 'AD']
    v=compare(x,y,1)
    assert v['paired']==[len(x),0] and v['only']==[0,0]
    assert v['equal']==[0.,0.]
    y[0]['q']=y[0]['debit']=y[0]['net']=0
    assert compare(x,y,1)['only']==[1,0]


def test_scheduled_and_conditional_sales():
    from series03.rules140 import rules
    p=example()
    p.close[121,0,:2]=[110.,108.]
    r=rules(p)
    for delay,expected in [(0,[1,1,2,8]),(1,[1,2,3,8])]:
        for k,t in zip('ABCD',expected):
            b=execute(p,r[k],Scenario(delay=delay))
            assert b[0]['sell']==54+t
    p.close[121,0,0]=np.nan
    h=rules(p)
    assert h['C'].anchor[120,0]==h['B'].anchor[120,0]==8
    assert np.array_equal(r['A'].signal,h['B'].signal)


def test_staggered_evenings():
    from series03.rules141 import rules
    from series03.night import scaled
    p=example()
    r=rules(p)
    assert r['A'].accept[120,0] and not r['B'].accept[120,0]
    assert np.flatnonzero(r['D'].signal[120]).tolist()==[0,5,10,15]
    assert not r['D'].signal[121].any()
    x=execute(p,r['A'],Scenario())
    assert scaled(x,x,1)==[0.,0.]


def test_breadth_does_not_count_target():
    from series03.rules142 import others
    x=np.arange(17)[None,:]<10
    assert others(x)[0,0]==9 and others(x)[0,-1]==10
    x[0,0]=False
    assert others(x)[0,0]==9 and others(x)[0,-1]==9


def test_low_sequence_and_retest():
    from series03.rules143 import labels
    v=labels(np.array([90,80,80,90]),np.array([81,81,81,81]),
             np.array([80,80,79,85]),np.array([88,90,93,85]),np.full(4,100.))
    assert np.array_equal(v,np.eye(3,4,dtype=bool))


def test_gap_and_diffuse_declines():
    from series03.rules144 import split
    o=np.array([[[100.,99.,98.,97.],[80.,80.,80.,80.],[100.,80.,80.,80.]]])
    c=o.copy()
    c[0,0]-=1
    c[0,2,0]=80.
    masks,initial=split(o,c,np.full((1,3),100.))
    assert np.array_equal(np.vstack(masks),np.eye(3,dtype=bool))
    assert initial.tolist()==[[False,True,False]]


def test_hour_volume_available_before_order():
    from series03.rules145 import ratio
    p=example()
    p.volume[120,:,40:46]*=2
    p.volume[120,:,46:]=np.nan
    assert np.allclose(ratio(p,40)[120],2.)
    p.low[100:120,0,45]=np.nan
    assert np.isfinite(ratio(p,40)[120,0])
    p.low[99,0,45]=np.nan
    assert np.isnan(ratio(p,40)[120,0])


def test_time_and_volume_centres():
    from series03.rules146 import levels
    p=example()
    for arr in (p.close,p.high,p.low):
        arr[120,0,39]=80
    p.volume[120,0,39]*=10
    a,b,c,d=levels(p)
    assert a[120,0]<b[120,0]<d[120,0]<c[120,0]==100.
    p.volume[119,0,25]=np.nan
    assert np.isnan(levels(p)[1][120,0])


def test_six_ranges_and_missing_history():
    from series03.rules147 import crossing
    l=np.array([9,9,10,9,9,8,7],float)[:,None]
    h=np.array([10,11,11,11,11,10,7.5])[:,None]
    ok,(a,b,c)=crossing(l,h,h)
    assert np.flatnonzero(ok).tolist()==[5,6]
    assert a[5] and b[5] and c[5] and not a[6] and not c[6]
    l[0]=np.nan
    assert np.flatnonzero(crossing(l,h,h)[0]).tolist()==[6]


def test_recovery_before_repeated_drop():
    from series03.rules148 import rules
    p=example()
    p.close[120,0,39]=80
    p.close[120,0,42]=110
    r=rules(p)
    assert r['A'].signal[120,0] and r['B'].accept[120,0] and not r['C'].accept[120,0]
    p.close[120,0,45]=110
    h=rules(p)
    assert h['A'].signal[120,0] and not h['B'].accept[120,0]


def test_full_candle_under_band():
    from series03.rules149 import rules
    p=example()
    p.low[120,0,45]=69
    p.high[120,0,45]=110
    r=rules(p)
    assert r['D'].signal[120,0] and r['A'].signal[120,0] and not r['C'].signal[120,0]
    p.high[120,0,45]=72
    assert rules(p)['C'].signal[120,0]


def test_peers_exclude_own_return():
    from k12dev import NAMES
    from series03.rules150 import background
    x=np.ones((1,17))
    i,j=map(NAMES.index,['SBER','VTBR'])
    x[0,i]=-5
    ok,t=background(x,np.zeros((1,1)))
    assert t[2][0,i] and not t[2][0,j]
    x[0,j]=np.nan
    assert not background(x,np.zeros((1,1)))[0][0,i]


def test_pair_with_embargo_and_direction():
    from series03.rules151 import choose
    p=example()
    p.first=0
    g=np.tile([-4.,-3.,-3.,-2.5],(4,1))
    u=np.tile([1,-1,1,-1],(4,1))
    l,h=choose(p,g,g<0,u)
    assert l[0,0] and h[0,2] and l[1,1] and h[1,3]
    assert l[2,0] and not l[3].any()


def test_first_night_and_first_recovery():
    from series03.rules152 import phases
    x=np.arange(60,dtype=float)[:,None]%2
    x[55:58,0]=[-10,-14,-13]
    a,b,c=phases(x,x<0)[2]
    assert a[55,0] and b[56,0] and c[57,0]
    x[54,0]=np.nan
    assert not any(w[55,0] for w in phases(x,x<0)[2])


def test_prior_location_unchanged_after_drop():
    from series03.rules153 import regimes
    x=np.arange(100,dtype=float)[:,None]
    x[51:]=0
    assert regimes(x)[1][0][51,0] and regimes(x)[1][2][52,0]
    x[51]=np.nan
    assert regimes(x)[0][51,0] and not regimes(x)[0][52,0]


def test_night_sequence_after_missing_bar():
    from series03.rules154 import times
    x=np.zeros((12,1),bool)
    x[[5,6,7,9]]=True
    a,b,c,d=times(x,np.ones_like(x))
    assert [np.flatnonzero(y).tolist() for y in (a,b,c)]==[[5],[6],[9]]
    ok=np.ones_like(x)
    ok[4]=False
    assert not times(x,ok)[3].any()


def test_one_sector_tie():
    from k12dev import NAMES
    from series03.rules155 import one
    z=np.zeros((1,17))
    i,j=sorted(map(NAMES.index,['SBER','VTBR']))
    z[0,[i,j]]=-2
    winner=one(z<0,z)
    assert winner[0,i] and not winner[0,j] and winner.sum()==1


def test_quote_resumption_at_decision():
    from series03.rules156 import availability
    p=example()
    p.present[120,0,44]=False
    p.present[120,1,39]=False
    a,b,c=availability(p)
    assert a[120,0] and not b[120,0] and not c[120,0]
    assert not a[120,1] and b[120,1] and c[120,1]


def test_calendar_month_is_from_previous_year():
    import pandas as pd
    from series03.rules157 import month
    from k12dev import NAMES
    d=pd.to_datetime(['2018-06-01','2019-06-30','2019-07-01'])
    inputs=pd.DataFrame(dict(record_date=d[:1],ticker=[NAMES[0]]))
    assert month(d,inputs)[:,0].tolist()==[False,True,False]


def test_last_weekday_and_weekend():
    import pandas as pd
    from series03.rules158 import dates
    a,w,c=dates(pd.to_datetime(['2021-01-29','2021-01-31','2021-02-01','2021-03-31']))
    assert a.ravel().tolist()==[False,False,True,True]
    assert w.ravel().tolist()==[1/3,1.,1.,1.]
    assert c.ravel().tolist()==[False,True,True,False]


def test_evening_limit_and_market_rescue():
    from series03.rules159 import rules
    from dataclasses import replace
    p=example()
    p.close[119,0,45]=115.
    p.close[120,0,45]=90.
    p.market[120,46,3]=99.
    r=rules(p)
    p.low[120,0,46]=r['A'].anchor[120,0]
    p.low[120,0,47]=85
    for k,status in zip('ABC',['carry','cancel','carry']):
        assert execute(p,r[k],Scenario())[0]['status']==status
    p.low[120,0,47]=99
    h=execute(p,r['C'],Scenario())[0]
    assert h['route']=='rescue' and h['buy']==48 and h['sell']==55


def test_halves_have_independent_commissions_and_one_exit():
    from series03.rules160 import rules,trade
    p=example()
    p.close[119,0,45]=115.
    p.close[120,0,46]=90.
    p.close[120,0,47]=120.
    for delay,k in [(0,'B'),(1,'C')]:
        b,parts=trade(p,rules(p),Scenario(delay=delay))
        assert parts[k][1][0]['q']>0
        assert np.array_equal(b['A'][0],b[k][0])
        assert b['A'][0]['fee']==sum(v[0]['fee'] for v in parts['A'])


def test_morning_limit_needs_strict_cross():
    from dataclasses import replace
    p=example()
    r=rules138.rules(p)['A']
    a=replace(r,exit='offer_am',anchor=np.full_like(r.anchor,102.))
    p.high[121,0,1]=102.
    x=execute(p,a,Scenario())
    assert x[0]['sell']==62
    p.high[121,0,1]=103.
    x=execute(p,a,Scenario())
    assert x[0]['sell']==55 and x[0]['x']==102 and x[0]['status']=='offer'
    assert execute(p,a,Scenario(delay=1))[0]['sell']==62


def test_scheduled_late_leg_waits_for_1130():
    from dataclasses import replace
    p=example()
    r=rules138.rules(p)['A']
    h=replace(r,exit='morning',anchor=np.full_like(r.anchor,10))
    assert execute(p,h,Scenario())[0]['sell']==64
    p.present[121,0,10]=False
    assert execute(p,h,Scenario())[0]['sell']==65


def test_joint_turnover_uses_complete_prior_nights():
    from series03.rules163 import weights
    p=example()
    p.volume[120,:,8]=1
    assert weights(p,46)['B'][120,0]==1
    p.volume[80:120,:,8]=50000
    assert weights(p,46)['B'][120,0]==.5
    p.present[118:120,0,8]=False
    assert weights(p,46)['C'][120,0]==.5


def test_quantity_precedes_open():
    from dataclasses import replace
    p=example()
    r=replace(rules138.rules(p)['A'],exit='shares')
    p.open[120,0,46]=70.35
    x=execute(p,r,Scenario())
    p.open[120,0,46]=60.
    y=execute(p,r,Scenario())
    assert x['q'][0]==y['q'][0]>0
    p.open[120,0,46]=70.36
    assert execute(p,r,Scenario())['status'][0]=='protected'


def test_opening_news_changes_only_sale():
    from series03.rules165 import rules
    p=example()
    p.close[119,0,45]=115.
    p.close[121,0,:2]=[97,96]
    r=rules(p)
    assert [r[k].anchor[120,0] for k in 'ABC']==[1,8,8]
    p.close[121,0,:2]=[115,115]
    t=rules(p)
    assert [t[k].anchor[120,0] for k in 'ABC']==[8,2,1]
    assert np.array_equal(t['C'].signal,r['C'].signal)
    assert execute(p,t['B'],Scenario(delay=1))[0]['sell']==57


def test_reuse_strictly_after_sale():
    from series03.rules166 import rules,trade
    p=example()
    p.close[119,0,45]=115.
    p.close[:120,:,0]=p.close[:120,:,1]
    p.close[121,0,:2]=[90.,88.]
    p.open[121,0,1]=90.
    r=rules(p)
    b,_=trade(p,r,Scenario())
    assert b['B']['q'][1]==0 and b['C']['q'][1]>0
    assert b['C']['sell'][0]==55 and b['C']['buy'][1]==2
    m=matrices(p,b['C'],Scenario())
    assert m['net'][1,0]==b['C']['next_net'][0]+b['C']['net'][1]
    assert b['C']['debit'][1]<b['D']['debit'][1]
    p.present[121,0,1]=False
    assert trade(p,r,Scenario())[0]['C']['q'][1]==0


def test_five_session_episode_is_causal():
    from series03.rules167 import masks
    n=np.zeros((14,2),bool)
    n[:,0]=True
    r=masks(n,np.ones_like(n),-np.arange(28.).reshape(n.shape))
    for k,t in zip('ABCD',[[1,6],[3,8],[1,6],[0,5]]):
        assert np.flatnonzero(r[k].any(1)).tolist()==t
        assert r[k][:,int(k=='A')].sum()==2


def test_loss_sequence_depends_only_on_realized_own_cash():
    from book import FIELDS
    from series03.rules168 import apply
    p=example()
    p.first=0
    x=np.zeros(4,dtype=FIELDS)
    x['day']=[0,2,4,6]
    x['net']=[-8,20,10,5]
    x['o']=120
    x['q']=2
    x['sell']=62
    y=x.copy()
    y['q']=1
    y['net']=[-4,6,3,2]
    p.close[4,0,45]=120
    for k,v in zip('ABC',[[2,0,2,2],[2,1,1,2],[2,0,2,2]]):
        assert apply(p,k,x,y,np.zeros_like(x))['q'].tolist()==v


def test_priority_excludes_unavailable_and_breaks_ties():
    from series03.rules169 import choose
    e=np.array([[False,True,True],[False,False,False]])
    assert choose(e,0).tolist()==[[False,True,False],[False]*3]
    assert choose(e,np.array([-3,-1,-2]))[0,2]


def test_history_needs_both_sessions_before_decision():
    from series03.rules170 import counts
    e=np.ones((254,2),bool)
    assert counts(e)[[0,1,2,-1],0].tolist()==[0,0,1,251]


def test_typical_delay_uses_only_previous_events():
    from series03.rules171 import schedule
    e=np.zeros((40,1),bool)
    e[[0,2,4,8,14,24,32],0]=True
    assert schedule(e,False)==[(24,0,27),(32,0,37)]
    assert len(schedule(e,True))==7


def test_sector_tie_is_resolved_on_panel_order():
    from series03.rules172 import rank
    h=rank(np.array([-3,-2,-2]),np.array([3,1,2]),np.array([1,2,3]))
    assert [a.tolist() for a in h]==[[0,1],[1,2],[1,2]]


def test_isolated_signal_does_not_clear_mass_risk():
    from series03.rules173 import cooldown
    assert cooldown([2,1,3,2,0,3]).tolist()==[True,True,False,False,True,True]


def test_weekend_uses_live_rate_only():
    import pandas as pd
    from series03.rules174 import calendar
    g,r=calendar(pd.to_datetime(['2018-01-05','2018-01-08','2018-01-09']),np.array([.01,.06,.02]))
    assert g.tolist()==[3,1,1] and np.allclose(r,[.03,.02,.02])


def test_pressure_requires_both_past_sides():
    from series03.rules175 import constrained
    a=np.full((22,1),1.e7)
    b=a.copy()
    a[:5]=1
    b[1:5]=1
    b[21]=1
    assert constrained(a,b)[21,0]==1
    b[5]=np.nan
    assert constrained(a,b)[21,0]==.5


def test_two_slots_respect_lower_turnover():
    from dataclasses import replace
    p=example()
    p.volume[:120,:,47]=1000
    r=replace(rules138.rules(p)['A'],budget='common_two',weight=.5)
    x=execute(p,r,Scenario())
    y=execute(p,replace(r,entry=47),Scenario())
    assert x['limit'][0]==y['limit'][0]==500000


def test_auction_impact_precedes_any_reentry():
    from series03.rules177 import rules,trade
    p=example()
    p.close[119,0,45]=115.
    p.close[:120,:,0]=p.close[:120,:,1]
    p.close[121,0,:2]=[90.,88.]
    for delay in (0,1):
        b,_=trade(p,rules(p),Scenario(delay=delay))
        assert b['B']['q'][1]==0 and b['C']['q'][1]>0
        assert b['C']['sell'][0]==55+delay and b['C']['buy'][1]==2+delay
    p.close[121,0,1]=91.
    b,_=trade(p,rules(p),Scenario())
    assert b['C']['sell'][0]==55 and b['C']['q'][0]>0
    assert b['C']['q'].sum()==b['C']['q'][0]

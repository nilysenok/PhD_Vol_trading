"""Small panels only, no historical prices."""
import numpy as np
from series04.test_holds import example,Scenario,trade


def test_two_losses_are_required_and_delay_matches():
    from . import rules218
    p,e=example()
    p.close[121,0,:2]=[100.,99.]
    from unittest.mock import patch
    with patch.object(rules218,'signal',return_value=(e.astype(float),e.astype(float),e)):
        u=rules218.rules(p)
        assert np.flatnonzero(u['A'].signal[:,0]).tolist()==[121]
        x=trade(p,u,Scenario(delay=1),rules218.GROUPS)
        assert [x[k]['buy'][0] for k in 'ABCD']==[3,9,47,3]
        assert x['D']['sell'][0]==47 and not x['D']['future_net'].any()
        assert x['C']['sell'][0]==224
        p.present[121,0,47:53]=False
        f=trade(p,u,Scenario(delay=1),rules218.GROUPS)
        assert f['D']['early_miss'][0] and f['D']['sell'][0]==224 and f['C']['q'][0]==0
        p.close[121,0,1]=100.
        assert not rules218.rules(p)['A'].signal.any()


def test_exclude_dates_first_with_stable_ties():
    from .runner import tails
    from .verify import stress
    a=np.zeros((10,17),int)
    a[[0,2,4,8],0]=300
    a[[1,7],1]=220
    assert tails(a,5)==stress(a,5)==[0.,3.]


def test_two_recovery_groups_can_overlap_but_neither_falls():
    from .rules219 import masks
    a,b,c=masks(np.array([1.,2.,3.,4.,np.nan]),np.array([3.,2.,2.,5.,1.]),2.5)
    assert a.tolist()==[False,False,True,False,False]
    assert b.tolist()==[True,True,False,False,False]
    assert c.tolist()==[True,False,False,True,False]


def test_evening_choice_cannot_use_tomorrow_f():
    from . import rules220,rules218
    from series04 import rules179
    from unittest.mock import patch
    p,e=example()
    data=e.astype(float),e.astype(float),e
    with patch.object(rules218,'signal',return_value=data),patch.object(rules179,'signal',return_value=data):
        for f,signal in [(101.,False),(99.,True)]:
            p.close[121,0,1]=f
            u=rules220.rules(p)
            assert all(u[k].accept[120,0] for k in 'BCD')
            b=trade(p,u,Scenario(),rules220.GROUPS)
            assert bool(b['A']['q'][0])==signal
            assert b['B']['sell'][0]==(278 if signal else 56)
            assert b['D']['sell'][0]==(62 if signal else 56)
            assert b['C']['sell'][0]==278
            rules220.payment(b['A'],b['B'],Scenario())


def test_hour_trough_strictness_and_small_range():
    from .rules221 import masks
    q=np.array([[[100.,100.,100.25,99.75,101.,100.,99.],
                 [100.,100.,100.,100.,101.,99.,99.]]])
    a,b,c=masks(q)
    assert a.all() and b.tolist()==[[True,False]] and c.all()


def test_exact_mean_equality_is_not_a_second_loss():
    from .rules222 import below
    assert not below(.3,[.1,.2,.3,.3,.4,.5])
    assert below(.29999999,[.1,.2,.3,.3,.4,.5])


def test_gap_split_equality_and_remainder():
    from .rules223 import masks
    a,b,c=masks(np.array([102,102,100,99,99]),np.array([101,100,98,98,97]),100,98)
    assert a.tolist()==[True,False,False,False,False]
    assert b.tolist()==[False,True,False,False,False]
    assert c.tolist()==[False,False,False,False,True]


def test_causal_window_and_tie_breaks():
    from .rules224 import past_window,leaders
    y=np.ones((5,17))
    y[3]=3.
    a=past_window(y,3)
    assert np.isnan(a[2,:,0]).all() and (a[3]==1).all() and (a[4,:,-1]==3).all()
    valid=np.ones_like(y,bool)
    valid[0,12:]=False
    valid[1,0]=False
    b=leaders(y,valid)
    assert not b[0].any() and np.flatnonzero(b[1]).tolist()==[1,2,3,4,5,6]


def test_boundary_age_without_future_prices():
    from .rules225 import prior
    w=np.full((1,4,63),97.)
    w[:,:,0]=100.
    w[0,0,-1]=103.
    w[0,1,-1]=99.
    w[0,2,-3:]=101.
    w[0,3,-1]=94.
    a,b,c,d=prior(w)
    assert a.tolist()==[[True,False,False,False]] and b.tolist()==[[False,True,False,False]]
    assert c.tolist()==[[False,False,True,False]] and d.sum()==3


def test_gain_from_last_week_and_one_jump():
    from .rules226 import prior
    w=np.tile(np.linspace(100.,120.,61),(1,17,1))
    w[0,0,:56]=100.
    w[0,0,56:]=130.
    a,b,c,d=prior(w)
    assert d[0,0] and not a[0,0] and not b[0,0] and not c[0,0]
    assert a[0,1] and b[0,1] and c[0,1]


def test_market_down_permits_relative_laggard_and_one_sector_choice():
    from .rules227 import prior,SETS
    w=np.ones((1,17,61))
    i=np.ones((1,1,61))
    i[0,0,-1]=.9
    j,v=SETS[0]
    w[0,j,-1]=1.01
    w[0,v,-1]=.96
    a,b,c,d=prior(w,i)
    assert a[0,j] and b[0,j] and not a[0,v] and c[0,v] and d[0,j]


def test_equal_peak_resets_the_underwater_duration():
    from .rules228 import longest,rank
    w=np.array([[[3.,2.,3.,1.,1.,2.,3.],[3.,5.,4.,5.,6.,4.,6.]]])
    assert longest(w).tolist()==[[3,1]]
    valid=np.ones((1,17),bool)
    gain=np.full((1,17),1.2)
    gain[0,-1]=2
    selected=rank(np.zeros_like(gain),gain,valid)
    assert np.flatnonzero(selected[0]).tolist()==[0,1,2,3,4,16]


def test_two_completed_cycles_and_unfinished_fall():
    from .rules229 import sequence
    assert sequence([9.,12.,8.,13.,11.,14.,13.,15.])==(True,True,True)
    assert sequence([10.,14.,7.,14.,13.,9.])==(False,False,False)
    assert sequence([10.,9.,10.,10.,9.,10.])==(False,False,True)


def test_full_retracement_after_three_advances():
    from .rules230 import loss
    y=np.array([[4.,7.,6.,7.,8.,9.,6.],[6.,5.,8.,9.,10.,11.,7.],
                [4.,7.,6.,7.,8.,9.,5.],[4.,np.nan,6.,7.,8.,9.,5.]]).T
    a,b,c,d=loss(y,np.ones_like(y,bool))
    assert a[-1].tolist()==[False,True,True,False]
    assert b[-1].tolist()==[False,False,True,False] and np.array_equal(c,b|a)
    assert d.sum()==3


def test_acceleration_breakout_and_failed_bounce():
    from .rules231 import path
    a,b,c=path(*np.array([[10.,9.,10.,9.,7.],[10.,11.,10.5,10.,9.5],
                          [10.,11.,9.,10.,8.],[10.,11.,10.9,10.8,9.]]).T)
    assert a.tolist()==[True,True,False,True]
    assert b.tolist()==[False,True,False,False] and c.tolist()==[False,False,True,False]


def test_strict_worst_peer_and_missing_peer():
    from .rules232 import SETS,rivals
    x=np.zeros((3,17))
    g=SETS[1]
    x[0,g]=[-.03,-.01,-.02]
    x[1,g]=[-.03,-.03,-.01]
    x[2,g]=[-.03,np.nan,-.02]
    ok,w=rivals(x)
    assert w[0].sum()==1 and w[0,g[0]] and not w[1:].any()
    assert ok[0,g].all() and not ok[2,g].any()


def test_first_midday_low_and_initial_gain():
    from .rules233 import paths
    x=np.array([[[-4,-1,-4,-1,-1,-1,-1,-2],[2,1,-1,-4,-1,-1,-1,-2],[1,1,1,-2,1,1,1,-2]]])
    a,b,c=paths(x)
    assert a.tolist()==[[False,True,False]] and b.tolist()==[[True,False,False]]
    assert c.tolist()==[[False,True,True]]


def test_two_regular_sessions_and_one_gap():
    from .rules234 import split
    h,g,x=split(np.array([[100.],[81.],[88.]]),np.array([[100.],[90.],[81.]]))
    assert np.allclose(h[1:]+g[1:],x[1:]) and np.isnan(x[0,0])
    assert np.isclose(h[1,0],g[1,0]) and g[2,0]==0


def test_peak_reclaim_and_second_shock_resets_lookback():
    from .rules235 import recovery
    y=np.full((15,3),10.)
    y[10]=6.
    y[11]=[10.,8.,7.]
    y[12]=[9.,8.,7.]
    y[13]=5.
    m=np.full(15,10.)
    m[12]=8.
    f=np.zeros_like(y,bool)
    f[[10,13,14]]=True
    a,b,c,d=recovery(y,m,f)
    assert a[13].tolist()==[True,False,False] and b[13].tolist()==[False,True,False]
    assert c[13].tolist()==[True,True,False] and d.sum()==3


def test_drop_self_before_counting_morning_majority():
    from .rules236 import breadth
    seen=np.array([[True,True,True,False]])
    ok,many=breadth(seen,np.array([[True,True,False,True]]),2)
    assert ok.all() and many.tolist()==[[False,False,True,True]]
    assert breadth(seen,seen,3)[0].tolist()==[[False,False,False,True]]


def test_industry_equal_debit_excluding_self():
    from .rules237 import peers,SETS
    x=np.ones((2,17))
    i,j,k=SETS[1]
    x[0,[i,j,k]]=[.7,1.,1.2]
    x[1,k]=np.nan
    m=peers(x)
    assert np.isclose(m[0,i],1.1) and np.isclose(m[0,j],.95)
    assert np.isnan(m[1,j]) and m[1,k]==1.


def test_strict_positive_range_inclusive_quarter():
    from .rules238 import bottom
    y=np.array([[.15,.151,.1,.13]])
    assert bottom(y,np.array([[.3,.3,.1,.3]]),np.full_like(y,.10)).tolist()==[[True,False,False,True]]


def test_second_bar_containment_and_turnover():
    from .rules239 import masks
    def pairs(v):
        return np.array([v],float)
    a,b,c=masks(pairs([[11,10],[11,10],[11,11]]),pairs([[9,9],[9,8],[9,10]]),
                pairs([[12,11],[12,11],[12,11]]),pairs([[2,1],[2,1],[2,2]]),np.array([[2,3]]))
    assert a.tolist()==[[True,False,False]] and b.tolist()==[[False,False,True]]
    assert np.array_equal(a,c)


def test_equal_wallet_comparison_without_holdings():
    from types import SimpleNamespace
    from book import SCENARIOS,FIELDS
    from series04.longbook import EXTRA
    from .pair236 import compare
    p=SimpleNamespace(first=0,days=np.arange(12),split=6,nbars=np.ones((12,17)),market=np.ones((12,54,4)))
    books={k:np.zeros(0,dtype=FIELDS+EXTRA) for k in 'AB'}
    inputs={k:{k+'signal':np.zeros((12,17),bool)} for k in books}
    t=compare(p,books,SCENARIOS['base'],inputs)
    assert t['net']==[0,0] and t['cut']==[0,0]


def test_stop_after_first_recovery_or_missing_observation():
    from .rules240 import decide
    q=np.array([10.,9.,9.5,10.,9.,8.,12.,8.])
    assert decide(q,9.,np.full(8,10.),10.,11.)==(4,3,5)
    q[3]=np.nan
    assert decide(q,9.,np.full(8,10.),10.,11.)==(0,3,0)
    q[3]=10.
    assert decide(q,8.,np.full(8,10.),10.,10.)==(0,0,5)


def test_fixed_quantity_at_guard_and_no_repricing():
    from types import SimpleNamespace
    from decimal import Decimal
    from book import SCENARIOS
    from .rules241 import submit
    x=np.array([[[100.,100.,100.5]]])
    p=SimpleNamespace(close=x.copy(),open=x,present=np.isfinite(x),volume=x,shares={2:np.array([[40.]])})
    r={}
    for px in (100.5,90.,101.):
        x[0,0,2]=px
        result=submit(p,'A',0,0,2,Decimal(1000),1,SCENARIOS['base'],r)
        assert r['posted']==9 and (result is None)==(px>100.5)
    assert r['status']=='guard'
    x[0,0,2]=99.
    assert submit(p,'B',0,0,2,Decimal(1000),1,SCENARIOS['base'],r)[2]==4


def test_unchanged_budget_and_quantity_across_later_quotes_and_missing_slots():
    from types import SimpleNamespace
    from decimal import Decimal
    from book import SCENARIOS,allowance
    from .rules242 import submit,bounds,retry
    cfg=SCENARIOS['base']
    a=np.full((42,1,54),100.)
    v=np.full_like(a,200.)
    v[:,0,4]=150.
    p=SimpleNamespace(close=a.copy(),low=a.copy(),volume=v,open=a.copy(),present=np.isfinite(a))
    for opening,low,next_open in [(100.,100.,99.),(100.,100.,101.),(100.,100.,np.nan),
                                  (99.,98.,90.),(100.,99.,101.),(np.nan,np.nan,np.nan)]:
        p.med={}
        p.open[41,0,2]=opening
        p.low[41,0,2]=low
        p.open[41,0,4]=next_open
        p.present[41]=np.isfinite(p.open[41])
        p.volume[41,0,2:]=opening*next_open
        cap=bounds(p,'C',41,0,cfg,0)
        money=allowance(10000000,cap,cfg,1.)
        assert cap==15000 and money==Decimal(1500)
        r={'retry':0,'reason':''}
        out=submit(p,'C',41,0,2,money,1,cfg,r)
        assert r['frozen']==150000 and r['posted']==15
        if low==100.:
            assert out is None and retry(p,'C',r,cfg)
            assert (r['cancel_after'],r['cancelled'],r['retry'])==(2,3,4)
            result=submit(p,'C',41,0,4,money,1,cfg,r)
            assert r['reposted']==14 and (result is None)==(next_open!=99.)
        elif np.isfinite(low):
            assert out[0]==100. and not retry(p,'C',r,cfg)
        else:
            assert r['reason']=='no_open' and not retry(p,'C',r,cfg)


def test_open_only_does_not_replace_an_uncertain_limit():
    from types import SimpleNamespace
    from decimal import Decimal
    from book import SCENARIOS
    from .rules242 import submit,retry
    a=np.full((1,1,8),100.)
    p=SimpleNamespace(close=a.copy(),low=a.copy(),open=a,present=np.isfinite(a))
    p.low[0,0,3]=99.
    r={'retry':0}
    cfg=SCENARIOS['late']
    assert submit(p,'W',0,0,3,Decimal('1000'),1,cfg,r) is None
    assert r['reason']=='uncertain' and not retry(p,'W',r,cfg)
    p.low[0,0,3]=100.
    assert submit(p,'W',0,0,3,Decimal('1000'),1,cfg,r) is None
    assert retry(p,'W',r,cfg) and r['retry']==6


def test_decline_in_four_previous_volume_windows():
    from .rules243 import restrict
    a=np.repeat([10.,8.,6.,4.],5)
    a[-1]=1.
    assert restrict('B',a,9.)==4. and restrict('C',a,9.)==1.
    assert np.isnan(restrict('B',a[1:],9.))
    a[:5]=8.
    assert restrict('B',a,9.)==9.


def test_select_before_opening_no_second_attempt():
    from .rules244 import choose
    e=np.array([[False,True,True],[True,True,True],[True,False,True],[False,False,False]])
    scores=np.array([[5.,3.,3.],[np.nan,np.nan,np.nan],[0.,8.,1.],[1.,2.,3.]])
    assert np.array_equal(choose(e,scores),np.eye(3,dtype=bool)[[1,0,2,0]]&e)


def test_sale_on_recovery_not_dependent_on_opening():
    from types import SimpleNamespace
    from .rules245 import first,due
    y=np.zeros((5,1,54))
    y[0,0,0]=10.
    y[2,0,45]=10.
    p=SimpleNamespace(close=y)
    assert first(p,'A',0,0,0,0,None) and not first(p,'C',0,0,0,0,None)
    assert due(p,'C',0,0,0,0,0,None,224)==154
    y[0,0,50]=10.
    assert first(p,'C',0,0,0,0,None) and due(p,'C',0,0,0,0,0,None,224)==224


def test_price_market_and_two_drops_before_the_first_sale():
    from types import SimpleNamespace
    from .rules246 import level,settle
    from book import SCENARIOS
    y=np.ones((7,1,54))
    y[0,0,45],y[1,0,45]=15.,11.
    y[2,0,:2]=[12.,10.]
    y[2,0,7]=12.
    p=SimpleNamespace(close=y,market=np.full((7,54,4),2.),present=np.zeros_like(y,bool))
    p.market[2,7,3]=1.
    assert [level(p,k,2,0,0,7) for k in 'ABC']==[True,True,False]
    y[2,0,7]=13.
    assert level(p,'C',2,0,0,7)
    p.present[3,0,46]=True
    assert settle(p,'A',2,0,0,0,0,SCENARIOS['late'],100)==224


def test_auction_rebound_vs_previous_sector_level():
    from types import SimpleNamespace
    from .rules247 import recovery,SETS,SECTOR
    y=np.ones((5,17,54))
    j,t=SETS[0]
    p=SimpleNamespace(close=y)
    y[3,t,1]=1.01
    assert recovery(p,2,j,1,1.)==(True,False)
    y[3,j,1]=1.01
    assert recovery(p,2,j,1,1.02)==(False,True)
    assert recovery(p,2,np.flatnonzero(SECTOR<0)[0],1,1.)==(True,False)


def test_occupy_until_fourth_morning_on_missing_close():
    from types import SimpleNamespace
    from .rules248 import decision
    y=np.ones((1,1,54))
    p=SimpleNamespace(close=y,low=y*.9,high=y*1.1,market=np.ones((1,54,4)))
    p.market[0,44,3]=2.
    y[0,0,50]=np.nan
    assert not any(decision(p,k,0,0,.8,1,None) for k in 'ABC')
    y[0,0,50]=.9
    assert decision(p,'A',0,0,.91,1,None) and not decision(p,'A',0,0,.89,1,None)
    assert decision(p,'B',0,0,.8,1,None) and not decision(p,'C',0,0,.9,1,None)

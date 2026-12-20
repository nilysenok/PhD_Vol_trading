"""Small complete-session examples. No external files."""
from types import SimpleNamespace
import numpy as np
import pytest
from book import Scenario,matrices
from .longbook import trade,block,order
from .verify import replay
from .rules178 import deadlines


def example():
    a=np.full((139,17,54),100.)
    v=np.full_like(a,100000.)
    c=a.copy()
    p=SimpleNamespace(days=range(19),first=120,open=a,high=a.copy(),low=a.copy(),volume=v,
                      close=c,present=np.isfinite(a),med={},lot=np.ones(a.shape[:2],int),
                      market=np.full((139,54,4),100.),nbars=np.isfinite(a).sum(2),
                      daily=np.ones(a.shape[:2],int),payouts={},rf=np.full(19,.0001))
    e=np.zeros((139,17),bool)
    e[120,0]=True
    p.close[120,0,-1]=95.
    p.close[121,0,-1]=98.
    p.close[122,0,-1]=98.
    return p,e


@pytest.mark.parametrize('h',[1,3,5,10])
def test_marks_and_cash_at_each_horizon(h):
    p,e=example()
    p.open[120+h,0,8]=104.
    cfg=Scenario()
    r=order(p,np.zeros_like(e,float),np.ones_like(e,float),e,54*h+8)
    b=trade(p,dict(A=r),cfg,[('A',)])['A']
    m=matrices(p,b,cfg)
    assert m['active'].sum()==h+1 and m['net'].sum()==b['net'].sum()
    assert m['exp'][0,0]<.16 and m['exp'][h,0]<.16
    if h>2:
        assert m['net'][2,0]==0 and m['active'][2,0]
        assert m['net'][1,0]==3*100*b['q'][0]
    sig=dict(Asignal=e[120:],Aaccept=e[120:],Aweight=np.ones_like(e[120:],float),Aanchor=r.anchor[120:])
    n,x,l,*_=replay(p,sig,b,'A',cfg,46,np.full(m['net'].shape,cfg.reserve))
    assert np.array_equal(n,m['net']) and np.array_equal(l,m['active']) and np.allclose(x,m['exp'])
    b['future_net'][0,h-1]+=1
    with pytest.raises(AssertionError):
        replay(p,sig,b,'A',cfg,46,np.full(m['net'].shape,cfg.reserve))


def test_calendar_lock_and_sale_delay():
    p,e=example()
    assert np.flatnonzero(block(p,np.ones_like(e),5)[:,0]).tolist()==[120,126,132]
    v=np.full_like(e,2.,dtype=float)
    v[120,0]=0
    v[121:124,0]=[.2,.1,1]
    z=np.full_like(v,-2.)
    r=deadlines(v,z,e)
    assert r['B'][120,0]==3*54+46 and r['C'][120,0]==2*54+46
    u=order(p,v,z,e,r['C'])
    b=trade(p,dict(A=u),Scenario(delay=1),[('A',)])['A']
    assert b['sell'][0]==2*54+47 and b['buy'][0]==47


def test_reentry_block_and_cash_after_realized_loss():
    p,e=example()
    u=order(p,p.close[:,:,45],p.high[:,:,45],e,3*54+8)
    e[123,0]=True
    with pytest.raises(AssertionError):
        trade(p,dict(A=u),Scenario(),[('A',)])
    e[123,0]=False
    e[124,0]=True
    p.open[123,0,8]=85.
    b=trade(p,dict(A=u),Scenario(),[('A',)])['A']
    assert b['q'][0]>b['q'][1]>0 and b['net'][0]<0


def test_new_low_after_a_missing_close():
    from .rules179 import deadlines
    p,e=example()
    p.close[119:125,0,45]=[104,95,np.nan,94,104,89]
    p.close[121,0,1]=90
    r=deadlines(p,e)
    assert [r[k][120,0] for k in 'ABCD']==[208,278,154,62]


def test_weekly_ordinary_calendar():
    from .rules180 import dates,normalized
    p,_=example()
    e=dates(p)
    assert np.flatnonzero(e[:,0]).tolist()==[120,126,132]
    assert np.flatnonzero(e[:,1]).tolist()==[125,131]
    assert np.allclose(normalized(np.array([[5,10],[3,12]]),np.array([[2,8],[6,24]])),[2,0])


def test_weekly_decline_and_other_stock_majority():
    from .rules181 import major,lag,week
    p,_=example()
    y=p.close[:,:,45]
    y[:]=100+np.sin(np.arange(len(y))[:,None])
    y[120]=105.
    y[120,0]=90.
    assert lag(y,5)[120,0]==y[115,0] and np.isnan(lag(y,5)[4,0])
    assert all(t[2][120,0] for t in week(p))
    x=np.array([[-1]+[1]*6+[-1]*6+[np.nan]*4],float)
    assert not major(x)[0,0]
    x[0,7]=1
    assert major(x)[0,0]
    x[0,12]=np.nan
    assert not major(x)[0,0]


def test_multiple_declines_and_false_recovery():
    from .rules182 import path
    y=np.array([[100,96,96,96,96,96],[100,99,98,97,96,95],[100,97,96,95,96,94]],float).T
    a,b,c,m=path(y)
    assert a[-1].tolist()==[True,False,False] and b[-1].tolist()==[False,True,True]
    assert c[-1].tolist()==[False,False,True]
    assert m[-1].all() and not m[:-1].any()


def test_weekly_levels_shift_and_repeat():
    from .rules183 import phases
    y=np.tile(np.sin(np.arange(70)[:,None]),(1,3))
    y[65:69,0]=1.
    y[65:69,1]=-1.
    y[66,2]=-10.
    y[68,2]=1.
    y[-1]=-8.
    a,b,c,d=phases(y)[2]
    assert a[-1,0] and b[-1,1] and c[-1,2] and d[-1].all()
    assert not c[-1,0] and not a[-1,2]
    y[60,0]=np.nan
    assert not phases(y)[2][-1][-1,0]


def test_wait_keeps_original_deadline():
    from .rules184 import choose
    y=np.array([80,79,80,89])[:,None]
    v=np.array([0,1,1,1])[:,None]
    assert list(choose(y,v,0,0,85))==[(2,True),(3,True),(1,True)]
    assert list(choose(y,v,0,0,90))[1]==(3,False)


def test_intraday_decision_observes_no_opening_bar():
    from .rules185 import morning
    p,_=example()
    p.close[120,1:,7]=103.
    p.high[:120,:,2]=110.
    assert all(v[120,0] for v in morning(p))
    p.high[120,:,8]=500.
    assert all(v[120,0] for v in morning(p))
    p.present[120,0,3]=False
    p.low[120,0,3]=np.nan
    assert not any(v[120,0] for v in morning(p))


def test_sensitivity_frozen_before_loss():
    from .rules186 import slope
    y=np.exp(np.sin(np.arange(110)[:,None])*.01)
    x=y**2
    x[-5:]*=.6
    assert np.isclose(slope(x,y)[-1,0],2)
    assert np.isnan(slope(x,np.ones_like(y))[-1,0])


def test_nearest_precedes_the_week_and_never_uses_self():
    from .rules187 import nearest
    x=np.arange(100)*.001
    y=np.exp(np.stack([x,x,2*x],axis=1))
    y[-5:,1]=100.
    assert nearest(y)[-1].tolist()[:2]==[1,0]
    y[-6,1]=np.nan
    assert nearest(y)[-1].tolist()[:2]==[2,-1]


def test_sector_order_distinguishes_renewed_decline():
    from .rules188 import stages
    w=np.array([[-3,1],[0,-1],[-1,-1],[0,-1],[-1,.5]])
    assert tuple(stages(w))==(True,True,True)
    w[0,1]=-1
    assert not stages(w)[0]


def test_rank_recovers_from_known_index_minimum():
    from .rules189 import rank
    y=np.array([[100,100,100],[91,89,85],[92,89,85],[93,89,90],[94,89,96],[95,89,99]],float)
    i=np.array([100,90,92,94,96,98])
    o=y[:-1].copy()
    o[2,1]=95.
    assert rank(y,i,o)==(0,[1,1,0])
    i[-1]=89
    assert rank(y,i,o) is None


def test_former_trend_is_frozen_before_loss():
    from .rules190 import before
    y=np.ones((25,1))*100
    i=y.copy()
    y[19]=125
    y[-1]=110
    a,b,c,ok=before(y,i)
    assert a[-1,0] and b[-1,0] and not c[-1,0] and ok[-1,0]
    y[-1]=95
    assert not before(y,i)[1][-1,0]


def test_liquidity_uses_previous_complete_windows():
    from .rules191 import masks
    v=np.full((150,1),10.)
    v[-2:,0]=[5.,30.]
    x=np.full_like(v,-.1)
    assert all(w[-1].all() for w in masks(v,x))
    v[-4,0]=np.nan
    assert not masks(v,x)[-1][-1,0]


def test_gap_and_regular_move_cover_five_sessions():
    from .rules192 import split
    y=np.array([100,100,100,100,100,95],float)[:,None]
    o=y.copy()
    o[-1]=90
    g,h=split(y,o)
    assert g[-1]<0<h[-1] and np.isclose(g[-1]+h[-1],np.log(.95))
    o[1]=np.nan
    assert np.isnan(split(y,o)[0][-1,0])


def test_fixed_and_rolling_anchors_only_after_extended_morning():
    from .rules193 import deadlines
    p,e=example()
    y=p.close[:,:,45]
    y[120:123,0]=[90.,99.8,100.]
    d=order(p,y,y,e,278)
    r=deadlines(p,d)
    assert [r[k][120,0] for k in 'ABC']==[154,100,154]
    assert all(v[120,0]==56 for v in deadlines(p,order(p,y,y,e,56)).values())


def test_exit_depends_on_actual_delayed_entry():
    from .rules194 import response
    p,e=example()
    y=p.close[:,:,45]
    y[120:125,0]=[95,94,94,91,92]
    p.open[120,0,47]=92
    p.execute=response
    u=order(p,y,y,e,278)
    for k,expected in [('A',[100,209]),('B',[154,278])]:
        for delay,stamp in enumerate(expected):
            b=trade(p,{k:u},Scenario(delay=delay),[(k,)])[k]
            assert b['sell'][0]==stamp


def test_gain_must_cover_both_fees_and_already_elapsed_interest():
    from .rules195 import response
    p,_=example()
    y=p.close[:,:,45]
    y[119:125,0]=[110,99,100.14,100.2,100.1,105]
    deadlines=[response(p,k,120,0,100,100,1000700,Scenario(),278) for k in 'ABCD']
    assert deadlines==[154,262,208,278]


def test_earlier_recovery_for_full_previous_week():
    from .rules196 import limits
    p,_=example()
    p.market[120:123,45,3]=[95,97,100]
    p.close[120:123,0,45]=[95,100,102]
    assert limits(p,120,0)[:2]==[154,100]
    p.close[117,0,45]=np.nan
    assert limits(p,120,0)[1]==278


@pytest.mark.parametrize('delay,missing,sale',[(0,(),51),(1,(),52),(0,(51,),52),(1,(52,),278),(0,(51,52),278)])
def test_same_session_liquidation_or_kept_prior_deadline(delay,missing,sale):
    from .rules197 import early
    p,e=example()
    p.early=early
    p.attempted=lambda k,i,j,o,q,cfg: True
    p.close[120,0,50]=98.
    for slot in missing:
        p.open[120,0,slot]=p.close[120,0,slot]=np.nan
        p.present[120,0,slot]=False
    p.nbars=p.present.sum(2)
    u=order(p,p.close[:,:,45],p.high[:,:,45],e,278)
    cfg=Scenario(delay=delay)
    b=trade(p,dict(B=u),cfg,[('B',)])['B']
    m=matrices(p,b,cfg)
    assert b['early_due'][0]==51+delay and b['sell'][0]==sale
    assert b['early_miss'][0]==(sale==278)
    assert m['active'].sum()==(6 if sale==278 else 1)
    sig=dict(Bsignal=e[120:],Baccept=e[120:],Bweight=np.ones_like(e[120:],float),Banchor=u.anchor[120:])
    n,x,l,*_=replay(p,sig,b,'B',cfg,46,np.full(m['net'].shape,cfg.reserve))
    assert np.array_equal(m['net'],n) and np.allclose(m['exp'],x) and np.array_equal(m['active'],l)


def test_calendar_break_never_overrides_an_earlier_sale():
    from .rules198 import early,execute
    p,_=example()
    p.long_break=np.zeros(139,bool)
    p.long_break[122]=True
    assert execute(p,'A',120,0,100,100,1000700,Scenario(),278)==154
    assert execute(p,'A',120,0,100,100,1000700,Scenario(),100)==100
    p.long_break[120]=True
    assert early(p,'B',120,0,100,100,Scenario())
    p.close[120,0,50]=101
    assert not early(p,'B',120,0,100,100,Scenario())
    assert execute(p,'B',120,0,100,100,1000700,Scenario(),278)==278


def test_first_observed_gap_can_trigger_on_final_morning():
    from .rules199 import deadline
    p,e=example()
    p.open[125,0,1]=98.
    assert deadline(p,e)[120,0]==272
    p.open[121,0,1]=92.
    assert deadline(p,e)[120,0]==56


def test_missing_evening_has_observable_due_and_continues_next_day():
    from .rules200 import decisions
    p,e=example()
    p.present[121,0,45:]=False
    p.close[121,0,45:]=p.open[121,0,45:]=np.nan
    p.nbars=p.present.sum(2)
    p.search_forward=p.allow_next=True
    due=decisions(p,e)[2]
    u=order(p,p.close[:,:,45],p.high[:,:,45],e,due)
    cfg=Scenario(delay=1)
    b=trade(p,dict(C=u),cfg,[('C',)])['C']
    assert b['due'][0]==101 and b['sell'][0]==109
    sig=dict(Csignal=e[120:],Caccept=e[120:],Cweight=np.ones_like(e[120:],float),Canchor=due[120:])
    n,x,l,*_=replay(p,sig,b,'C',cfg,46,np.full((19,17),cfg.reserve))
    assert n.sum()==b['net'].sum() and l.sum()==3


@pytest.mark.parametrize('lots,delay,missing',[(1,0,False),(3,0,False),(5,1,False),(5,0,True)])
def test_trim_mark_remaining_and_release_on_sale_only(lots,delay,missing):
    from .trim import FIELDS,fill
    from .verify_trim import replay as audit_sale
    p,e=example()
    p.extra_fields=FIELDS
    p.special_fill,p.special_replay=fill,audit_sale
    cfg=Scenario(capital=17*(lots*101),delay=delay)
    p.close[121,0,45]=102
    p.open[121,0,46:48]=101.255
    p.open[125,0,8]=101.625
    if missing:
        p.open[121,0,46:53]=p.close[121,0,46:53]=np.nan
        p.present[121,0,46:53]=False
        p.nbars=p.present.sum(2)
    u=order(p,p.close[:,:,45],p.high[:,:,45],e,278)
    b=trade(p,dict(A=u),cfg,[('A',)])['A']
    assert b['q'][0]==lots and b['trim_q'][0]==(0 if missing else lots//2)
    assert b['trim_miss'][0]==missing
    m=matrices(p,b,cfg)
    sig=dict(Asignal=e[120:],Aaccept=e[120:],Aweight=np.ones_like(e[120:],float),Aanchor=u.anchor[120:])
    def run():
        return replay(p,sig,b,'A',cfg,46,np.full(m['net'].shape,cfg.reserve))
    n,x,l,*_=run()
    assert np.array_equal(n,m['net']) and np.allclose(x,m['exp']) and np.array_equal(m['active'],l)
    if lots>1 and not missing:
        assert b['trim_sell'][0]==100+delay and x[1,0]>x[2,0]
        b['trim_credit'][0]+=1
        with pytest.raises(AssertionError):
            run()


def test_release_only_after_completed_date_and_condition():
    from .rules202 import select
    p,e=example()
    e[122:133:2,0]=True
    p.close[119,0,45]=110
    p.close[124,0,45]=111
    due=np.full(e.shape,56)
    d=select(p,e,due)
    assert d['B'][122,0] and not d['D'][122,0]
    assert not d['A'][124,0] and d['A'][126,0]
    assert not d['C'][122,0] and d['C'][124,0]


def test_priority_after_common_block():
    from .rules203 import schedules
    p,h=example()
    w=np.zeros_like(h)
    r=w.copy()
    w[120:123,:2]=True
    r[120,0]=True
    e,_,_,a,b,c=schedules(p,h,w,r)
    assert e.sum()==2 and a.sum()==1 and b.sum()==2 and c.sum()==1
    assert a[120,0] and b[120,1] and c[120,0]


def test_history_includes_only_older_positions_still_open_at_decision():
    from .rules204 import active
    from book import FIELDS
    a=np.zeros(4,dtype=FIELDS)
    a['day']=[1,2,2,6]
    a['q']=[1,1,1,1]
    a['sell']=[54*5+45,54*4+46,54*5+8,54*5+8]
    a['j']=range(4)
    assert active(a,6)['j'].tolist()==[1,2]


def test_state_changes_only_after_completed_mark_or_empty_date():
    from .rules205 import last_positive
    from book import FIELDS
    from .longbook import EXTRA
    a=np.zeros(1,dtype=FIELDS+EXTRA)
    a['day']=1
    a['sell']=278
    a['net']=90
    a['next_net']=100
    a['future_net'][0,:5]=[0,120,0,0,-20]
    assert not last_positive(a,2) and not last_positive(a,3)
    assert last_positive(a,4) and not last_positive(a,7) and last_positive(a,8)


def test_two_session_breadth_needs_the_same_names():
    from .rules206 import breadth
    y=np.ones((3,13))*100
    y[1,1:]=98
    y[2,0]=95
    a,b,c=breadth(y)
    assert a[-1,0] and not b[-1,0] and c[-1,0]
    y[0,2]=np.nan
    assert not any(m[-1,0] for m in breadth(y))


def test_postpone_skips_no_longer_than_two_sessions():
    from .rules207 import postpone
    p,e=example()
    e[120,:3]=True
    ok=np.zeros_like(e)
    ok[121,0]=ok[122,1]=ok[123,2]=True
    f,a,due=postpone(e,ok)
    assert f.sum()==3 and a.sum()==2 and not a[122,2]
    assert due[121,0]==224 and due[122,1]==170


def test_limit_touch_is_not_a_fill_and_open_is_not_seen_before_posting():
    from .rules208 import submit
    from decimal import Decimal
    p,_=example()
    row={}
    def call(k):
        return submit(p,k,120,0,46,Decimal(1000),1,Scenario(),row)
    assert call('B') is None and row['posted']==10
    p.low[120,0,46]=99.
    assert call('B')[0]==100. and call('U') is None
    p.open[120,0,46]=99.
    assert call('U')[0]==100. and row['posted']==10
    p.open[120,0,46]=101.
    assert call('A') is None and row['status']=='guard' and row['posted']==9


def test_dates_removed_use_cash_date():
    from .rules209 import late
    import pandas as pd
    p=SimpleNamespace(days=pd.to_datetime(['2018-03-20','2020-03-19','2020-03-23','2020-03-24']))
    assert late(p,np.array([1,1,5,1]))==.05


def test_confirmed_next_open_or_same_evening():
    from .rules210 import deadlines
    p,e=example()
    y=p.close[:,:,45]
    y[120:123,0]=[95,100,101]
    a,c=deadlines(y,e)
    assert a[120,0]==163 and c[120,0]==154
    y[120,0]=101
    a,c=deadlines(y,e)
    assert a[120,0]==55 and c[120,0]==224

"""Small calendars with known outcomes and no external inputs."""
import numpy as np


def test_calendar_collision_keeps_first_and_uses_previous_gaps():
    from .rules211 import schedule
    m=np.repeat(np.arange(6),20)
    d=np.array([2,8,15,24,31,42])
    assert schedule(d,m,'C')==[(2,20),(24,40),(42,60)]
    assert schedule(d,m,'B')==[(42,49)]
    assert len(schedule(d,m,'A'))==6


def test_two_names_share_capacity_and_charge_previous_loss():
    from .test_holds import example,Scenario,order,trade
    p,e=example()
    e[125,0]=True
    p.open[124,1,8]=50.
    p.volume[100:120,1,2]=50000
    p.peer={(k,d,j):1-j for k,j in zip('AD',[0,1]) for d in [120,125]}
    r={k:order(p,e,e,np.roll(e,j,axis=1),224,2) for k,j in zip('AD',[0,1])}
    b=trade(p,r,Scenario(),[('A','D')])
    assert np.array_equal(b['A']['limit'],b['D']['limit'])
    assert b['A']['limit'][0]==50000000 and b['A']['limit'][1]<40000000
    p.med={}
    p.low[:120,1,2]=np.nan
    b=trade(p,r,Scenario(),[('A','D')])
    assert not b['A']['q'].any() and not b['D']['q'].any()


def test_only_completed_sales_and_overnight_interest():
    from .rules213 import choose
    from .test_holds import example,Scenario,order,trade
    p,e=example()
    p.years=np.repeat([2015,2016,2017],[5,7,7])
    h=trade(p,dict(D=order(p,e,e,e,62)),Scenario(),[('D',)])['D']
    h['net']=1
    assert choose(p,'B',0,0,h) and not choose(p,'B',5,0,h)
    assert choose(p,'B',12,0,h) and choose(p,'A',12,0,np.repeat(h,3))
    h['sell']=278
    assert choose(p,'B',5,0,h) and not choose(p,'B',12,0,h)


def test_censor_current_year_and_avoid_double_counting_overload():
    from .rules214 import choose
    from .test_holds import example,Scenario,order,trade
    p,e=example()
    p.years=np.repeat([2015,2016],[5,14])
    p.before=np.ones((19,17))*100
    p.large=np.zeros_like(p.before,bool)
    h=np.repeat(trade(p,dict(D=order(p,e,e,e,62)),Scenario(),[('D',)])['D'],4)
    h['over_in'][0]=h['over_out'][0]=True
    assert choose(p,'C',7,0,h)
    h['day'][3]=5
    assert not choose(p,'C',7,0,h)
    p.large[5,0]=True
    h['x'][3]=99
    assert choose(p,'B',5,0,h)
    h['day'][3]=2
    p.large[2,0]=True
    assert not choose(p,'B',5,0,h)


def test_twenty_sessions_and_switch():
    from .rules215 import choose,first
    from .test_holds import example,Scenario,order,trade
    p,e=example()
    e[[100,119,126],0]=True
    assert list(first(e)[e])==[100,100,120,120]
    h=trade(p,dict(D=order(p,e,e,e,62)),Scenario(),[('D',)])['D']
    h['over_in']=[True,False]
    h['over_out']=[False,True]
    assert choose(p,'B',10,0,h)==.5 and choose(p,'B',10,0,h[:1])==1.


def test_collision_defers_long_order_but_not_deadline():
    from .rules216 import assign,SETS
    w=np.zeros((20,17),bool)
    h=w.copy()
    j,v=SETS[0]
    w[4,j]=w[12,j]=True
    h[4,j]=h[11,j]=h[13,v]=True
    a,b=assign(w,h,'A')
    assert a[6,j]==170 and a[13,j]==224 and b.sum()==3
    assert assign(w,h,'B')[0][4,j]==278
    h[11,j]=False
    assert not assign(w,h,'C')[1][13,v]


def test_joint_priority_does_not_anticipate_tomorrows_shock():
    from .rules217 import assign
    n=np.zeros((20,2),bool)
    w=n.copy()
    h=n.copy()
    n[[2,8,15],0]=True
    w[[2,9,16],0]=True
    h[[2,7,14],0]=True
    a=assign(n,w,h)
    assert a[:,0].sum()==7 and list(a[[2,8,14,16],0])==[1,1,3,2]
    n[15,0]=False
    assert np.array_equal(assign(n,w,h),a)


def test_common_lot_respects_split_fee_and_passive_entry():
    from .economics import payment
    from .trim import FIELDS
    from book import FIELDS as STANDARD
    x=np.zeros(1,dtype=STANDARD+FIELDS)[0]
    x['side'],x['o'],x['x'],x['route']=1,100.,120.,'limit'
    x['q'],x['trim_q'],x['trim_price']=100,50,110.
    assert payment(x,100,True)==1000500
    assert payment(x,100,False)==1149195
    assert payment(x,50,False)==(274945-137)+(299940-150)

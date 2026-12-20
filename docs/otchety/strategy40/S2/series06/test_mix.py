"""A rejected earlier opportunity cannot depend on a later shock."""
import numpy as np
from series04.test_holds import example,Scenario


def test_priority_locks_until_next_date_after_deadline_even_if_unfilled():
    from .rules292 import merge
    from .verify_mix import merged
    p,a=example()
    t=a.copy()
    t[[121,124,125],0]=True
    a[129,0]=True
    x=merge(p,a,t)
    assert np.array_equal(x,merged(p,a,t))
    assert np.flatnonzero(x[:,0]).tolist()==[120,125] and x[120,0]==1 and x[125,0]==2
    a[120,0]=False
    assert merge(p,a,t)[120,0]==2


def test_day_uses_only_previous_n_reserve_and_honors_shortened_horizon():
    from .rules293 import wait,recent
    p,a=example()
    y=np.zeros_like(a)
    y[123:126,0]=True
    old=recent(a,5)
    assert not old[120,0] and old[125,0] and not old[126,0]
    b,h=wait(a,y)
    assert b.sum()==1 and b[123,0] and h[123,0]==62
    y[123,0]=False
    assert not wait(a,y)[0].any()


def test_repeat_needs_previous_sale_and_c_does_not_move_to_later_day():
    from .rules294 import assign,prepare
    from book import FIELDS
    p,a=example()
    y=np.zeros_like(a)
    y[123,0]=True
    f=y.copy()
    f[122,0]=True
    assert assign(p,a,1,'C',y,f)[0].sum()==1
    code,due,parent=assign(p,a,1,'A',y,f)
    assert code[123,0]==3 and due[123,0]==62
    p.episode={'A':parent}
    p.origin={'A':code}
    p.release={'A':parent+4}
    earlier=np.zeros(1,dtype=FIELDS)
    row={'day':3,'j':0}
    prepare(p,'A',row,Scenario(),earlier)
    assert row['effective']==0
    earlier['q']=1
    earlier['sell']=170
    prepare(p,'A',row,Scenario(),earlier)
    assert row['effective']==0
    earlier['sell']=62
    prepare(p,'A',row,Scenario(),earlier)
    assert row['effective']==1 and row['episode']==0


def test_replay_needs_completed_sales_from_other_entry_slots():
    import pytest
    from series05.verify import split_replay
    from .at_open import mixed
    from .rules292 import build
    from .rules294 import prepare
    from series04.longbook import order
    p,a=example()
    y=np.zeros_like(a)
    y[122,0]=True
    r=order(p,np.zeros_like(a,float),np.ones_like(a,float),a,224)
    parent=np.full(a.shape,-1)
    parent[a|y]=0
    p.episode={'D':parent}
    due=np.full(a.shape,224)
    due[a]=62
    due[y]=116
    orders=build(p,{1:(r,2),3:(r,10)},dict(D=a+3*y),dict(D=due))
    p.extra_fields.extend([('episode','i4'),('effective','i1')])
    p.adjust,p.prepare=True,prepare
    cfg=Scenario()
    b=mixed(p,orders,cfg,[('D',)])['D']
    assert list(b['buy'])==[2,10] and b['effective'].all()
    active=(a|y)[p.first:]
    sig=dict(Dsignal=active,Daccept=active,Dentry=p.entries['D'][p.first:],
             Dweight=np.ones_like(active,float),Danchor=due[p.first:])
    from series04.verify import settled
    args=(p,sig,b,'D',cfg,sig['Dentry'],np.minimum(cfg.reserve,settled(b,cfg,len(active))))
    p.check_weight=lambda k,d,j,prior:int(d==0 or len(prior)==1)
    with pytest.raises(AssertionError):
        split_replay(*args)
    p.history=b
    assert split_replay(*args)[0].sum()==b['net'].sum()


def test_late_signal_never_blocks_an_earlier_order_or_reuses_sale_cash():
    from .rules295 import combine
    p,d=example()
    t=d.copy()
    d[125,0]=True
    t[[124,126,127],0]=True
    c=combine(p,d,t)
    assert np.flatnonzero(c[:,0]).tolist()==[120,125,127]
    assert list(c[[120,125,127],0])==[2,3,2]


def test_mixed_pressure_ignores_earlier_orders_and_requires_one_weak_peer():
    from .rules296 import GROUP,weight
    p,e=example()
    j,v=np.flatnonzero(GROUP==GROUP[0])[:2]
    p.entries={k:np.full(e.shape,31) for k in 'AB'}
    p.origin={'B':e.astype(int)}
    p.origin['B'][120,[j,v]]=2
    p.weak={31:np.zeros_like(e)}
    p.weak[31][120,j]=True
    assert weight(p,'B',120,j,[])==0 and weight(p,'A',120,j,[])==1
    p.entries['B'][120,v]=28
    p.weak[31][120,v]=True
    assert weight(p,'B',120,j,[])==1 and weight(p,'A',120,j,[])==.5


def test_terminal_calendar_reserved_after_short_sale_even_if_next_shock_is_earlier():
    from .rules297 import schedule
    p,m=example()
    s=np.zeros_like(m)
    late=s.copy()
    late[[120,121,124,125],0]=True
    again=late.copy()
    again[122:124,0]=True
    code,due,parent,slots=schedule(p,m,s,late,again)
    assert np.flatnonzero(code['C'][:,0]).tolist()==[120,122,125]
    for k in 'CU':
        assert code[k][122,0]==3 and parent[k][122,0]==0 and code[k][125,0]==2
    assert due['C'][122,0]==116 and due['U'][122,0]==62
    assert due['B'][125,0]==224 and due['T'][125,0]==62
    assert slots[126,12]==43 and code['W'][126,12]==4 and due['W'][126,12]==224
    assert code['V'][120,0]==4 and due['V'][120,0]==62 and slots[120,0]==2
    code,due,_,_=schedule(p,m,m,late,again)
    assert not code['C'][122,0] and due['A'][120,0]==224 and due['D'][120,0]==62

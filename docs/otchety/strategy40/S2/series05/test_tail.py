"""Small isolated examples only, no historical records."""
import numpy as np
import pytest
from series04.test_holds import example,Scenario,trade


@pytest.mark.parametrize("key,night",[('A',1),('B',1),('C',2),('D',0)])
@pytest.mark.parametrize("lots,delay,miss",[(1,0,False),(3,1,True),(5,1,False),(2,0,False)])
def test_partial_cash_after_recovery(key,night,lots,delay,miss):
    from .trim249 import FIELDS,fill
    from .verify_trim249 import replay as verify_partial
    from series04.verify import replay
    from series04.longbook import order
    from book import matrices
    p,e=example()
    p.extra_fields=FIELDS
    p.special_fill,p.special_replay=fill,verify_partial
    cfg=Scenario(capital=17*(lots*101),delay=delay)
    p.close[121,0,45]=101.
    p.open[121:123,0,46:48]=101.255
    p.open[124,0,8]=101.625
    if miss and night:
        p.open[120+night,0,46:53]=p.close[120+night,0,46:53]=np.nan
        p.present[120+night,0,46:53]=False
        p.nbars=p.present.sum(2)
    u=order(p,p.close[:,:,45],p.high[:,:,45],e,224,2)
    b=trade(p,{key:u},cfg,[(key,)])[key]
    assert b['q'][0]==lots and b['trim_q'][0]==(lots//2 if night and not miss else 0)
    assert b['trim_miss'][0]==bool(miss and night)
    m=matrices(p,b,cfg)
    sig={key+x:y for x,y in [('signal',e[120:]),('accept',e[120:]),('weight',np.ones_like(e[120:],float)),
                              ('anchor',u.anchor[120:])]}
    def run():
        return replay(p,sig,b,key,cfg,2,np.full(m['net'].shape,cfg.reserve))
    n,x,l,*_=run()
    assert np.array_equal(n,m['net']) and np.allclose(x,m['exp']) and np.array_equal(m['active'],l)
    if lots>1 and not miss and night:
        assert b['trim_sell'][0]==54*night+46+delay and x[night,0]>x[night+1,0]
        b['trim_credit'][0]+=1
        with pytest.raises(AssertionError):
            run()


def test_mark_ignores_future_sale_and_today_later_observations():
    from book import FIELDS
    from .rules250 import SETS,weight
    p,_=example()
    p.scenario=Scenario()
    a,b=SETS[0]
    rows=np.zeros(2,dtype=FIELDS)
    rows['day'],rows['j'],rows['o'],rows['q']=1,[a,7],100.,10
    rows['net']=999999
    for later in (50.,150.):
        p.close[125,:,2:]=later
        rows['net']*=-1
        assert weight(p,'A',5,b,rows)==.5 and weight(p,'B',5,b,rows)==0
        assert weight(p,'C',5,a,rows)==1.
    rows['net']=-1
    assert weight(p,'C',6,a,rows)==0. and weight(p,'C',26,a,rows)==1.


def test_new_entry_after_release_only_with_prior_reclaim():
    from .rules251 import assign
    p,n=example()
    n[123,0]=True
    p.close[119,0,45]=110.
    hit=np.ones_like(n)
    assert not assign(p,n,hit,'A')[124,0]
    assert assign(p,n,hit,'B')[124,0]==62
    p.close[122,0,45]=110.
    assert assign(p,n,hit,'A')[124,0]==62
    c=assign(p,n,hit,'C')
    assert c[123,0]==116 and not c[124,0] and not c[122,0]


def test_calendar_delay_only_with_five_closed_earlier_observations():
    from .rules252 import shifts
    p,e=example()
    p.first=50
    e[:]=False
    e[60:100:6,0]=True
    p.close[60:100:6,0,45]=95.
    a,b=shifts(p,e)
    assert np.flatnonzero(a[:,0]).tolist()==[90,96] and np.flatnonzero(b[:,0]).tolist()==[92,98]
    p.close[90:,0,45]=120.
    assert shifts(p,e)[1][92,0]


def test_calendar_short_week_does_not_reopen_on_sale_day():
    from .rules252 import block
    p,e=example()
    e[124,0]=e[125,0]=True
    assert np.flatnonzero(block(p,e,4)[:,0]).tolist()==[120,125]


def test_substitute_previous_strength_does_not_count_self():
    from .rules253 import choose,SETS
    j,v=SETS[0]
    r=np.full(17,.99)
    r[v]=1.01
    hot=np.ones(17,bool)
    weak=np.zeros_like(hot)
    gain=np.ones_like(r)
    assert choose('A',j,r,hot,weak,gain)==v and choose('C',j,r,hot,weak,gain)==v
    weak[j]=True
    assert choose('B',j,r,hot,weak,gain) is None


def test_yearly_transfer_uses_other_panel_and_only_previous_year():
    from .rules254 import choose
    from book import FIELDS
    p,_=example()
    p.years=np.array([2015]*9+[2016]*10)
    p.high_group=np.zeros((19,17),bool)
    p.high_group[0,1]=p.high_group[10,0]=True
    p.reference=np.full((19,17),100.)
    h=np.zeros(7,dtype=FIELDS)
    h['j']=1
    h['day']=[0,0,0,1,1,1,6]
    h['sell']=224
    h['x']=[100.,101.,99.,98.,97.,100.,102.]
    assert choose(p,'B',10,0,h)==1. and choose(p,'B',10,2,h)==0.
    assert choose(p,'B',10,1,h)==1. and choose(p,'A',10,1,h)==0.


def test_historical_limit_expires_after_three_fills():
    from book import FIELDS
    from .rules255 import choose
    p,_=example()
    p.scenario=Scenario(capital=100_000_000)
    p.bound={}
    h=np.zeros(4,dtype=FIELDS)
    h['buy']=2
    h['over_in'][0]=True
    choose(p,'A',10,0,h[:3])
    assert np.isclose(p.bound[10,0],1.e8/17)
    choose(p,'A',10,0,h)
    assert np.isinf(p.bound[10,0])
    h['over_out'][-1]=True
    assert choose(p,'B',10,0,h)==.5 and choose(p,'B',10,0,h[:-1])==1.


def test_mixed_morning_first_and_reserve_even_after_a_refusal():
    from .rules256 import assign
    n,m,w=[np.zeros((16,2),bool) for _ in range(3)]
    n[[0,5,6,11,12],:]=True
    m[[0,1,5,10],0]=True
    m[[1,6],1]=True
    w[0,1]=True
    a=assign(n,m,np.zeros_like(w))
    b=assign(n,m,w)
    assert np.flatnonzero(a[:,0]).tolist()==[0,5,10] and a[:,0].sum()==6
    assert np.flatnonzero(a[:,1]).tolist()==[0,6,11] and a[:,1].sum()==4
    assert np.flatnonzero(b[:,1]).tolist()==[1,6,11] and b[:,1].sum()==5
    m[1,1]=False
    assert not assign(n,m,w)[0,1] and assign(n,m,w)[5,1]==1


def test_combined_chronological_acceptance_never_blocks_an_earlier_source():
    from types import SimpleNamespace
    from .rules257 import calendars
    x,y,z=[np.zeros((20,1),bool) for _ in range(3)]
    x[[4,10,16]]=True
    y[[2,4,11]]=True
    z[[1,8,11]]=True
    source,(a,b,c)=calendars(SimpleNamespace(first=1),x,y,z)
    assert source[4,0]==1 and source[11,0]==2
    assert np.flatnonzero(a).tolist()==[4,10]
    assert np.flatnonzero(b).tolist()==[2,10]
    assert np.flatnonzero(c).tolist()==[1,8]


def test_ties_remove_earlier_dates_before_strongest_remaining_stock():
    from .economics import tails
    net=np.array([[300,100],[300,100],[400,0],[100,300],[100,200],[100,300]])
    row={}
    tails(net,'base',row,4)
    assert row['base_cut_early']==1 and row['base_cut_late']==2
    assert row['base_no3_worst']==3


def test_repeated_symbol_must_keep_unique_dates_and_signed_cash():
    from .attribution import filled,keyed,part
    b=np.array([(5,1,7,1111),(6,1,1,-1012),(7,1,0,0)],
               dtype=[(k,'i8') for k in ['day','j','q','net']])
    assert set(keyed(filled(b)))=={(5,1),(6,1)} and part(filled(b))==[2,.99]
    b['day'][1]=5
    with pytest.raises(AssertionError):
        keyed(filled(b))


def test_absolute_slot_uses_full_integer_width():
    from .attribution import absolute_slot
    assert absolute_slot(dict(day=np.int16(1703),sell=np.int16(224)))==92186

"""Synthetic auctions and late bars, independent of any historical panel."""
import numpy as np
from series04.test_holds import example,Scenario
from series04.longbook import order
from series06.at_open import mixed
from .orders import install,GROUPS
from .rules298 import calendar


def execute(p,x,cfg):
    src=order(p,np.zeros_like(x,float),np.ones_like(x,float),x,224)
    orders=install(p,src,calendar(np.full(x.shape,43)))
    return mixed(p,orders,cfg,GROUPS)


def test_late_order_guard_and_quantity_do_not_see_new_bars():
    for delay in (0,1):
        for px in (99.,100.5,100.51,np.nan):
            p,x=example()
            h=51+delay
            p.open[120,0,h]=px
            p.volume[120,0,h]=1.
            p.present[120,0,h]=np.isfinite(px)
            if delay:
                p.close[120,0,51]=10.
            b=execute(p,x,Scenario(delay=delay))
            row,=b['C']
            assert row['buy']==h and row['guard']==100.5 and row['posted']==5848
            assert b['A'][0]['buy']==49+delay and b['B'][0]['buy']==46+delay
            if px<=100.5:
                assert row['q']==row['posted'] and row['sell']==224
            else:
                assert not row['q'] and row['sell']==-1 and not row['future_net'].any()
                assert row['status']==('guard' if np.isfinite(px) else 'no_open')


def test_missing_previous_quote_cannot_post_or_choose_a_new_hour():
    p,x=example()
    p.close[120,0,48]=np.nan
    p.present[120,0,48]=False
    b=execute(p,x,Scenario())
    a,=b['A']
    assert a['status']=='filter' and not a['posted'] and not a['q'] and a['buy']==49
    assert b['T'][0]['q'] and b['D'][0]['q'] and not b['D'][0]['posted']


def test_ceiling_uses_only_preceding_dates_and_slots_known_before_the_first_order():
    from .rules299 import ceiling
    p,e=example()
    p.entries={'T':np.full(e.shape,10)}
    p.volume[:,0,10]=20000
    p.volume[:,0,46]=15000
    cfg=Scenario()
    for current in (0.,1000000.,np.nan):
        p.med={}
        p.volume[120,0,:]=current
        p.present[120,0,:]=np.isfinite(current)
        assert ceiling(p,'A',120,0,cfg,5e6)==2e6
        assert ceiling(p,'C',120,0,cfg,5e6)==1.5e6
        assert ceiling(p,'W',120,0,cfg,5e6)==5e6
        assert ceiling(p,'C',120,0,Scenario(delay=1),5e6)==5e6
    p.med={}
    p.volume[80:102,0,46]=np.nan
    assert np.isnan(ceiling(p,'C',120,0,cfg,5e6))


def test_partial_drop_is_decided_before_seeing_its_evening():
    from .rules300 import decide
    p,x=example()
    p.close[:120,:,45]=100+np.sin(np.arange(120)[:,None])
    h=np.full(x.shape,43)
    p.close[120,0,42]=80
    p.close[120,1,42]=105
    for cp,late in [(102,103),(84,82),(np.nan,90),(102,np.nan)]:
        p.close[120,:,45]=cp
        p.close[120,:,50]=late
        t,a,deep=decide(p,h)
        assert [int(t[k][120,0]) for k in 'ABC']==[46,43,51]
        assert [int(t[k][120,1]) for k in 'ABC']==[43,46,43]
        assert deep[120,0] and not deep[120,1] and a['C'][120,1]
        assert a['C'][120,0]==(late>=cp)
        assert a['B'][120,0] and a['A'][120,1]


def test_first_recovery_fixes_slot_and_a_rejection_cannot_trigger_a_second_order():
    from .rules301 import choices,GROUPS
    p,x=example()
    src=order(p,np.zeros_like(x,float),np.ones_like(x,float),x,224)
    h=np.full(x.shape,43)
    p.close[120,0,43]=101
    p.open[120,0,44]=105
    p.low[120,0,41:44]=[97,98,99]
    p.market[120,43,3]=99
    for late in (101.,105.,np.nan):
        p.close[120,0,45:49]=late
        times,m=choices(p,h)
        assert all(m[k][120,0] and times[k][120,0]==44 for k in 'ABC')
        assert all(not m[k][120,1] and times[k][120,1]==49 for k in 'ABC')
        b=mixed(p,install(p,src,times,m),Scenario(),GROUPS)
        for key in 'ABC':
            r,=b[key]
            assert r['buy']==44 and not r['q'] and r['status']=='guard'


def test_drop_at_hour_end_and_strict_threshold_are_known_before_last_open():
    from .rules302 import accept
    p,x=example()
    y=p.close[120,0]
    p.close[94,0,45]=95.
    y[45]=97.
    y[48]=95.
    assert accept(p,120,0,43)[0]==(False,False,False)
    y[48]=95.01
    assert accept(p,120,0,43)[0]==(False,True,False)
    p.open[120,0,49]=120.
    y[47]=94.
    assert accept(p,120,0,43)[0]==(True,True,False)
    y[45]=np.nan
    assert accept(p,120,0,43)==((False,True,False),(False,True,False))


def test_exact_equal_price_ratio_never_vetoes_trade_on_larger_volume():
    from .rules303 import accept
    p,x=example()
    y=p.close[120,0]
    y[45]=95.
    y[48]=85.5
    p.open[120,0,46]=90.
    p.volume[120,0,48]*=2
    assert accept(p,120,0,43)[0]==(False,False,True)
    y[48]=85.49
    assert accept(p,120,0,43)[0]==(False,False,False)
    p.volume[120,0,48]/=4
    p.volume[120,0,49]=np.nan
    assert accept(p,120,0,43)[0]==(True,True,True)
    p.volume[120,0,40]=0
    assert accept(p,120,0,43)[1]==(False,False,False)


def test_closes_at_the_reference_remain_in_the_volume_denominator():
    from .rules304 import conditions
    p,x=example()
    y=p.close[120,0]
    v=p.volume[120,0]
    y[43:46]=[100,101,99]
    v[45]=2*v[43]
    assert conditions(p,120,0,43)==(False,False,True)
    y[44]=100
    v[45]+=1
    assert conditions(p,120,0,43)==(True,True,True)
    y[43]=99
    assert not conditions(p,120,0,43)[2]
    v[44]=np.nan
    assert conditions(p,120,0,43) is None


def test_only_other_names_count_and_the_market_must_already_be_visible():
    from .rules305 import wait,OTHERS
    p,x=example()
    j=next(iter(OTHERS))
    u=OTHERS[j][0]
    z=np.zeros((*x.shape,12),bool)
    z[120,j,0]=True
    p.close[120,j,9]=99
    assert wait(p,120,j,10,z)==(True,True,False)
    z[120,u,0]=True
    p.close[120,u,9]=97
    assert wait(p,120,j,10,z)==(True,False,True)
    p.market[120,9,3]=np.nan
    p.close[120,u,9]=101
    p.close[120,j,45]=50
    assert wait(p,120,j,10,z)==(False,False,True)


def test_only_the_delayed_branch_depends_on_the_later_rebound():
    from .rules306 import plan
    p,x=example()
    y=p.close[120,0]
    h=np.full(x.shape,37)
    for value in (99.,100.,101.,np.nan):
        y[50]=value
        entry,mask=plan(p,h,x)
        assert not mask['A'][120,0] and mask['C'][120,0]
        assert entry['B'][120,0]==51 and mask['B'][120,0]==(value>=100.)
        assert entry['B'][120,1]==46 and mask['B'][120,1]

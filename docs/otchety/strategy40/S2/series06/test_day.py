"""No order may move forward to exploit an unavailable slot."""
import numpy as np
from dataclasses import replace
from series04.test_holds import example,Scenario
from .at_open import mixed


def test_lot_depends_only_on_twenty_earlier_sessions():
    from k12dev import lot_series
    v=np.full((45,1,2),100.)
    v[20:]=75.
    daily,lot=lot_series(v)
    assert daily[20]==75 and lot[20]==100 and lot[21]==25 and lot[40]==75
    v[20]=np.nan
    altered,prior=lot_series(v)
    assert altered[20]==0 and prior[20]==100 and prior[21]==0


def test_first_assigned_slot_survives_absence_refusal_and_later_candidate():
    from .rules267 import choose
    p,_=example()
    p.entries={}
    shape=(139,17,12)
    hit=np.zeros(shape,bool)
    hit[[120,121,124,125],0,:3]=True
    z=np.ones(shape)
    r=choose(p,'D',-z,z,hit)
    assert np.flatnonzero(r.signal[:,0]).tolist()==[120,125]
    p.present[120,0,10]=False
    p.open[120,0,10]=np.nan
    b=mixed(p,{'D':r},Scenario(),[('D',)])['D']
    assert list(b['buy'])==[10,10] and b[0]['status']=='no_open' and b[1]['q']
    no=replace(r,accept=np.zeros_like(r.signal))
    rows=mixed(p,{'D':no},Scenario(delay=1),[('D',)])['D']
    assert list(rows['buy'])==[11,11] and not rows['q'].any()
    assert (rows['status']=='filter').all()
    r.signal[124,0]=r.accept[124,0]=True
    with __import__('pytest').raises(AssertionError):
        mixed(p,{'D':r},Scenario(delay=1),[('D',)])


def test_pooled_half_hours_exclude_all_prices_from_the_decision_day():
    from .rules268 import pooled
    z=np.arange(13*12,dtype=float).reshape(13,1,12)
    m,s=pooled(z)
    assert np.isnan(s[4,0,0]) and m[5,0,0]==29.5 and m[10,0,0]==89.5
    z[10]=0
    assert pooled(z)[0][10,0,0]==m[10,0,0] and pooled(z)[0][11,0,0]!=m[11,0,0]


def test_recurring_uses_prior_hour_and_no_later_volume():
    from .rules269 import recurring
    p,_=example()
    y=np.ones((139,17,12))
    y[123,0,0]=-1
    p.close[123,0,9]=90.
    p.volume[121:125,0,4:10]=np.array([10.,20.,30.,5.])[:,None]
    a,b,c=recurring(p,y)
    assert a[124,0,0] and b[124,0,0] and c[124,0,0]
    p.volume[124,0,10]=2000
    p.close[123,0,10:16]=99.
    a,b,c=recurring(p,y)
    assert not a[124,0,0] and c[124,0,0]


def test_fixed_calendar_has_no_price_dependence_and_rotates_hours():
    from .rules270 import calendar
    p,_=example()
    data=np.zeros((340,17,12),bool)
    t,u,v=calendar(p,data)
    assert np.where(u[120:,0])[1].tolist()==[7,8,9,10,11,7]
    assert np.where(t[120:,0])[0].tolist()==list(range(0,220,42))
    assert np.array_equal(v,calendar(p,~data)[2]) and v[159,1,11]


def test_afternoon_queue_requires_completed_strict_loss_before_entry():
    from .rules271 import queue
    v=np.full(54,10.)
    v[31:33]=7.
    v[39]=9.
    assert queue(v,31)==40
    v[33]=9.5
    assert queue(v,31)==34
    v[45]=1.
    assert queue(v,40)==0


def test_activity_distinguishes_spike_tie_and_missing_reference():
    from .rules272 import activity
    v=np.array([[[[1.,2.,3.],[2.,2.,1.],[4.,4.,5.]]]])
    m=np.full((1,1,3),7.)
    assert [a.item() for a in activity(v,m)]==[False,True,True]
    v[0,0,2]=[6.,6.,6.]
    m[0,0,1]=np.nan
    assert [a.item() for a in activity(v,m)]==[True,False,False]

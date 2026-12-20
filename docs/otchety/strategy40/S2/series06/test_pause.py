"""Synthetic calendars, no stored inputs."""
from types import SimpleNamespace
import numpy as np
import pytest


@pytest.mark.parametrize('day,expected',[(1,0),(2,116),(3,62),(4,0)])
def test_retry_keeps_end_and_avoids_sale_date(day,expected):
    from .rules258 import schedule
    a,b=[np.zeros((10,1),bool) for _ in range(2)]
    a[1,0]=True
    b[1+day,0]=True
    due=schedule(a,a,b)[:,0]
    assert due[1]==62 and due[1+day]==expected
    b[3:5]=True
    assert schedule(a,a,b)[:,0].tolist()==[0,62,0,116,0,0,0,0,0,0]
    assert schedule(a,~a,b)[1,0]==224


def test_hour_orders_are_independent_of_future_evening_quotes():
    from .rules259 import planned
    first=np.zeros((12,2),bool)
    first[4]=True
    later=np.zeros_like(first)
    later[7]=True
    hour=first.copy()
    hour[4,0]=False
    one=planned(first,first,hour,~hour,later)
    two=planned(first,~first,hour,~hour,later)
    assert np.array_equal(one['C'],two['C']) and one['C'][4,0]==224 and one['C'][7,1]==62
    assert one['A'][7].sum()==124 and not two['A'].any()
    assert one['B'][6].sum()==232 and two['T'][6].sum()==232


def test_opposite_turnover_waits_for_observed_change_not_missing_data():
    from .rules260 import flipped
    v=np.array([[5.],[6.],[3.],[np.nan]])
    m=np.full_like(v,5.)
    assert flipped(v,m,0,0,1) and not flipped(v,m,0,0,2)
    assert not flipped(v,m,1,0,3) and flipped(v,m,1,0,2)


def test_evening_levels_do_not_read_future_recovery():
    from .rules261 import flags
    y=np.array([120.,90.,97.,180.])[:,None]
    index=np.array([100.,90.,100.,190.])[:,None]
    a,b,c=flags(y,index)
    assert a[2,0] and not b[2,0] and not c[2,0]
    assert not c[1,0] and c[3,0]
    index[2,0]=np.nan
    assert not flags(y,index)[1][3,0]


def test_empty_interval_minimum_starts_at_sale_and_stops_before_new_first_bar():
    from .rules262 import check
    from book import SCENARIOS
    a=np.full((5,1,54),100.)
    p=SimpleNamespace(first=0,close=a.copy(),low=a.copy(),scenario=SCENARIOS['base'],
                      initial=np.zeros((5,1),bool))
    p.initial[0,0]=True
    rows=np.array([(0,0,10,62,100.)],dtype=[('day','i4'),('j','i4'),('q','i4'),('sell','i4'),('x','f8')])
    p.close[3,0,1]=99.99
    p.low[1,0,7]=p.low[3,0,1]=1.
    assert check(p,'A',3,0,rows) and not check(p,'B',3,0,rows)
    assert check(p,'C',3,0,rows)
    p.low[1,0,8]=99.99
    assert not check(p,'C',3,0,rows)
    p.close[3,0,1]=90.
    assert check(p,'B',3,0,rows)
    rows['q']=0
    assert not check(p,'C',3,0,rows) and not check(p,'B',3,0,rows)


def test_support_excludes_stock_and_requires_twelve_other_prices():
    from .rules263 import support,SETS
    a=np.full((2,17,54),10.)
    p=SimpleNamespace(close=a.copy(),open=a)
    p.close[1,:7,1]=11.
    p.close[1,13:,1]=np.nan
    assert not support(p,'B',0,0,1) and support(p,'B',0,12,1)
    p.close[1,11,1]=np.nan
    assert not support(p,'B',0,12,1)
    u,v=SETS[0]
    p.close[1,v,1]=10.
    assert support(p,'C',0,u,1)
    p.close[1,v,1]=np.nan
    assert not support(p,'C',0,u,1)


def test_turnover_uses_complete_intervals_and_known_morning():
    from .rules264 import resources
    a=np.full((125,1,54),10.)
    p=SimpleNamespace(close=a.copy(),volume=a.copy(),low=a.copy())
    p.close[:,0,0]=11.
    p.volume[-1,0,1]=30.
    p.volume[-1,0,15]=np.nan
    v,m,q=resources(p)
    assert v[-1,0]==3 and m[-1,0]<m[-2,0]
    assert q[-2,0] and not q[-1,0] and not q[59,0]


def test_quantity_and_payment_bounds_are_set_before_the_second_open():
    from .rules265 import prepare,submit
    from decimal import Decimal
    from book import SCENARIOS
    cfg=SCENARIOS['base']
    initial=np.zeros((4,1),bool)
    initial[0]=True
    a=np.full((4,1,6),10.)
    p=SimpleNamespace(first=0,initial=initial,present=np.isfinite(a),open=a)
    history=np.array([(0,0,13,62,20.,15.)],
                     dtype=[('day','i4'),('j','i4'),('q','i4'),('sell','i4'),('o','f8'),('x','f8')])
    for k,qty in zip('ABC',(25,15,10)):
        r=dict(day=3,j=0,bound_cash=0,bound_q=0)
        prepare(p,k,r,cfg,history)
        assert submit(p,k,3,0,2,Decimal(1000),5,cfg,r)[2]==qty
        p.open[3,0,2]=200.
        check=dict(day=3,j=0,bound_cash=0,bound_q=0)
        prepare(p,k,check,cfg,history)
        assert r==check
        p.open[3,0,2]=10.


def test_intrahour_confirmation_is_not_filled_at_the_observed_close():
    from .rules266 import confirm
    y=np.array([[[100.,97.,96.,95.,96.,100.,104.,102.]]])
    p=SimpleNamespace(close=y,market=np.full((1,8,4),100.))
    assert [confirm(p,k,0,0) for k in 'ABC']==[4,5,6]
    y[0,0,2]=np.nan
    assert confirm(p,'B',0,0)==0
    p.market[0,1,0]=np.nan
    assert confirm(p,'C',0,0)==0

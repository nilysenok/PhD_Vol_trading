"""Proof cases for filtered and delayed intraday orders."""
import numpy as np


def test_confirmed_requires_unique_trough_and_recovery_before_order():
    from .rules273 import deceleration
    low=np.array([[7.,6.,5.,4.,5.,6.]])
    v=np.array([[2.,2.,2.,4.,2.,3.]])
    bar=np.array([[-1.,-1.,-1.,-1.,-1.,-1.]])
    assert all(x.item() for x in deceleration(-2.,-1.,low,v,low+1,bar))
    v[0,4]=4.
    a,b,c=deceleration(-2.,-1.,low,v,low+1,bar)
    assert a and not b and not c


def test_middle_and_peak_use_first_reached_close_even_without_next_prices():
    from .rules274 import trigger
    y=np.array([9.,8.,7.,8.,11.,12.])
    o=np.array([10.,9.,8.,7.,8.,11.])
    l=np.array([9.,8.,7.,7.,8.,10.])
    v=np.ones(6)
    assert trigger(o,y,l,v)==(4,5,6)
    y[4:]=np.nan
    l[4:]=np.nan
    assert trigger(o,y,l,v)==(4,0,0)
    y[3]=7.5
    assert trigger(o,y,l,v)==(0,0,0)


def test_side_changes_ignore_nights_but_keep_ties_and_missing_days():
    from .rules275 import infrequent
    y=np.ones((5,1,54))
    y[1]=0.5
    y[2,0,2]=0.5
    e=np.ones((5,1))
    assert infrequent(y,e)[3]
    y[2,0,4]=0.5
    assert not infrequent(y,e)[3]
    y[2,0,4]=np.nan
    assert not infrequent(y,e)[3]


def test_self_excluded_with_equal_middles_and_no_industry():
    from .rules276 import middle,peers,OTHERS
    z=np.arange(34,dtype=float).reshape(2,17,1)
    z[1,6:11]=25.
    result=middle(z)
    for j in range(17):
        assert np.array_equal(result[:,j],np.median(np.delete(z,j,axis=1),axis=1))
        if j in OTHERS:
            other=z.copy()
            other[:,j]+=77
            assert np.array_equal(peers(z)[:,j],peers(other)[:,j])
        else:
            assert np.isnan(peers(z)[:,j]).all()
    assert len(OTHERS)==10


def test_majority_excludes_target_and_counts_only_other_shocks():
    from .rules277 import breadth
    z=np.zeros((1,17,1))
    z[0,1:10]=1.
    z[0,0]=-1.
    a,b,c=breadth(z,-z,z<0,1.,1.)
    assert a[0,0] and not b[0,0] and c[0,0] and not c[0,1]
    z[0,10]=-1.
    a,b,c=breadth(z,-z,z<0,1.,1.)
    assert not a[0,0] and b[0,0] and c[0,0]


def test_sector_switch_excludes_zero_recovery_and_equal_bar():
    from .rules278 import lead
    a,b,c=lead(0.,-.1,.1,-.1,.2,0.)
    assert a and not b and not c
    a,b,c=lead(-.1,0.,-.2,-.1,.2,.3)
    assert not a and b and c
    assert not any(lead(0.,-.1,0.,0.,.1,.1))


def test_discount_uses_no_current_day_in_band_and_requires_complete_hour():
    from .rules279 import prior,discount
    x=np.ones((51,1))
    x[45:49]=-.5
    x[49]=-.4
    x[50]=99.
    v=prior(x)[50:]
    hour=np.ones((1,1,6))
    close=np.array([[[-.2]]])
    a,b,c=discount(v,hour,close)
    assert v.max()==1 and not a and b and c
    hour[0,0,3]=np.nan
    assert not discount(v,hour,close)[2]


def test_activity_ignores_today_and_requires_yesterday():
    from .rules280 import liquidity
    t=np.ones((28,1))
    w=t.copy()
    t[20:25]=.5
    t[25]=2.
    t[26]=np.nan
    w[25]=.5
    z=np.full((28,1,1),-2.)
    a,b,c=liquidity(t,w,z)
    assert a[26] and b[26] and c[26]
    assert not a[27] and not b[27] and not c[27]


def test_auction_split_rejects_ties_and_a_missing_prior_bar():
    from .rules281 import levels
    y=np.array([9.,9.1,9.3,9.2,9.3,8.])
    t=np.array([.9,.85,.85,.88,.95,1.])
    assert levels(y,10.,t,3)==(False,True,True)
    y[0]=10.
    assert not any(levels(y,10.,t,3))
    y[0]=11.
    assert levels(y,9.,t,3)[0]
    y[1]=np.nan
    assert not any(levels(y,9.,t,3))

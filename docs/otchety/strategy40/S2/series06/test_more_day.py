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

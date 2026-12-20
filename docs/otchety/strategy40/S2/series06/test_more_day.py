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

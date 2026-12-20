import numpy as np
import pytest
from axis251 import timeline,actual,common


def test_transfer():
    v = np.ones((18,4),bool)
    v[10,0] = False
    r = v.copy()
    r[:9,3] = False
    r[9:,0] = False
    u,l = timeline(v,r,np.ones_like(v))
    assert u[9].tolist()==[True,True,True,False]
    assert u[10].sum()==3 and l[10].sum()==4
    assert u[11].sum()==l[11].sum()==3
    assert common(u)[1]==1 and common(l)[1]==28/27
    assert (u[9:].sum(0)/v[9:].sum(0)).sum()/3==pytest.approx(1+1/216)
    with pytest.raises(AssertionError):
        actual(v,l,np.diff(l.astype(int),axis=0,prepend=0))


def test_sale_before_new():
    v = np.ones((18,4),bool)
    v[10,0] = False
    p = v.copy()
    p[:11,3] = False
    p[10,0] = True
    p[11:,0] = False
    actual(v,p,np.diff(p.astype(int),axis=0,prepend=0))
    p[10,0] = False
    with pytest.raises(AssertionError):
        actual(v,p,np.diff(p.astype(int),axis=0,prepend=0))


def test_absent_change():
    v = np.ones((9,1),bool)
    v[3:5] = False
    s = np.ones_like(v)
    s[3:] = False
    u,l = timeline(v,np.ones_like(v),s)
    assert l[3:6].all() and u[5,0] and not u[6,0]

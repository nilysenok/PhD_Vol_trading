from fractions import Fraction
import numpy as np
import pytest
import audit_blocks319 as a


def grid():
    return [np.tile(np.arange(6)[:,None],(1,n)) for n in (16,12)]


def test_exact_bound():
    values=[1e-14,-.1111,0.,.21,-.3,1e-93]*6
    for v,z in zip(values,a.rounded(values)):
        d=Fraction(int(z),a.SCALE)-Fraction(v)
        assert Fraction(1,a.SCALE)<=d<Fraction(2,a.SCALE)


def test_wrap():
    path=list(range(36))
    starts=np.full((1,12),35,dtype=int)
    assert a.upper(path,starts)[0]==(35+0+1)*12*a.SCALE+36*a.GAP


def test_common_loss():
    x=[[-1.]*48,[-.5]*36]
    y=[[-.1]*48,[2.]*36]
    reply=a.bounds({'x':x,'y':y},grid())
    assert (reply['first'],reply['second'],reply['total'])==(6,0,6)
    assert reply['fifth']<0 and len(reply['witness'])==5


def test_disjoint():
    x=[[-1.]*48,[1.]*36]
    y=[[1.]*48,[-1.]*36]
    reply=a.bounds({'x':x,'y':y},grid())
    assert reply['total']==0 and not reply['witness']


def test_zero_and_slack():
    assert not a.bounds({'zero':[[0.]*48,[-1e-14]*36]},grid())['total']


def test_bad():
    with pytest.raises(ValueError):
        a.rounded([1e15])
    with pytest.raises(ValueError):
        a.upper([1]*48,np.full((1,16),48,dtype=int))
    with pytest.raises(ValueError):
        a.bounds({},grid())

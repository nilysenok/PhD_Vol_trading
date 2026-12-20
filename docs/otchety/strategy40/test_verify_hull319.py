from fractions import Fraction
import numpy as np
import pytest
import verify_hull319 as v


def test_cycle():
    a,b=(np.full((2,n//3),n-1) for n in (48,36))
    used=set()
    c=dict(terms=[[1,1,2],[1,2,1]],group=0,total=3)
    w=v.shares(c,(a,b),used)
    assert w[47]==w[0]==w[1]==32 and w[48]==w[49]==w[83]==12
    assert used=={1} and sum(w)==132
    with pytest.raises(ValueError):
        v.shares(c,(a,b),used)


def test_exact():
    for value in (Fraction('-0.0100000005'),Fraction('0.0099999995'),0):
        result,raw=v.charge([value]*84,[10**8]*84)
        assert 0<result-raw*10**9<=6*10**8*84


def test_zero_weight():
    with pytest.raises(ValueError):
        v.shares(dict(terms=[[1,1,0]],group=0,total=0),([],[]),set())

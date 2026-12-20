"""Printed-number intervals on artificial values."""
import pytest
from fractions import Fraction as Q
from check_peer import I,equal_load


@pytest.mark.parametrize("text,lo,hi",[("−0,1",Q(-3,20),Q(-1,20)),("1",1,1),("10,25",Q(2049,200),Q(2051,200))])
def test_interval(text,lo,hi):
    result=I(text)
    assert (result.lo,result.hi)==(lo,hi)


@pytest.mark.parametrize("x,y,w,z,expected",[
    ("1","2","4","4",-1),("4","4","1","2",1),("1","2","1","2",0),
    ("−3","2","−5","2",2),("−3","3","−3","1",2)])
def test_rescale(x,y,w,z,expected):
    a=equal_load(x,y,w,z)
    assert a.lo==a.hi==expected


def test_unresolved():
    with pytest.raises(ValueError):
        equal_load("1,0","2,0","1,0","2,0").sign()


@pytest.mark.parametrize("a,b",[("0","3"),("2","0"),("0,0","0,1"),("1","−1")])
def test_zero(a,b):
    with pytest.raises(ValueError):
        equal_load("1",a,"2",b)

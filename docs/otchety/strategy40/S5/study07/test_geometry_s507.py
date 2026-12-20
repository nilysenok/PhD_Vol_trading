"""In-memory checks on invented keys and cash amounts, including zero and missing ratios."""
from fractions import Fraction as Q
import pytest
from study07.geometry import (inventory,keys,BASES,REMOVALS,ALTERNATIVES,BOUND,COMPARE,
                              Book,bridge)


def test_geometry():
    assert inventory()==(41,288,123,80,1640,144)
    assert sum(k[2]=='R1' for k in REMOVALS)==840
    assert sum(k[-1]=='R2' for k in COMPARE)==41
    assert {k[0] for k in BOUND}=={a for a,b in ALTERNATIVES}-{'E_REF'}


@pytest.mark.parametrize('items',[BASES,REMOVALS,ALTERNATIVES,BOUND,COMPARE])
def test_bad_keys(items):
    keys(items[::-1],items)
    for v in (items[:-1],(*items,items[0]),(*items[:-1],items[0]),(*items[:-1],('fake',))):
        with pytest.raises(ValueError):
            keys(v,items)


def test_zero_and_crossing():
    a=Book(2,2,1,2,Q(1,2))
    b=Book(4,4,0,4,1)
    r=bridge(a,b)
    assert r['delta']==3 and a.net<0 and b.net<0 and r['ratio']==Q(2,3)
    assert r['same_net']==r['same_x']==1
    assert r['frequency']==r['quality']==Q(3,2)
    assert bridge(a,a)['ratio'] is None
    assert bridge(a,a)['frequency']==0
    assert bridge(a,a)['same_x']==0
    assert bridge(Book(1,3,6,1,0),Book(2,2,6,2,1))['same_net']<0


def test_nonzero_carry_without_entries():
    hold=Book(0,1,3,1,1)
    flat=Book(0,0,0,0,0)
    r=bridge(hold,flat)
    assert r['delta']==2 and r['ratio']==Q(-1,2)
    assert r['frequency'] is r['quality'] is r['same_net'] is r['same_x'] is None
    assert bridge(hold,hold)['same_net']==0
    with pytest.raises(ValueError):
        Book(-1,2,0,0,0)

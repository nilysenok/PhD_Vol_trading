"""Artificial examples for the external S5-04 arithmetic check."""
from fractions import Fraction
import math

import pytest

from audit_s504 import compare, gaps


def test_identical_postings_need_not_give_same_difference_of_balances():
    # The same single payment rounded when added to a previous balance of 1.
    v=3./2**54
    w=(1.+v)-1.
    assert w>v
    a={'a':(v,v.hex(),v,19)}
    b={'a':(w,v.hex(),v,19)}
    assert compare(a,b)==(1,1,w-v)
    published,local=gaps([([(Fraction(w),Fraction(v))],[(Fraction(v),Fraction(v))])])
    assert published>0 and local==0
    z=math.nextafter(v,0.)
    with pytest.raises(ValueError,match='posting mismatch'):
        compare(a,{'a':(w,z.hex(),v,19)})
    with pytest.raises(ValueError,match='campaign sign'):
        compare(a,{'a':(0.,v.hex(),v,19)})
    with pytest.raises(ValueError,match='order keys'):
        compare(a,{})


def test_weighted_contrast_does_not_count_an_unmatched_cell_as_zero():
    def row(n):
        return Fraction(n),Fraction(n)
    groups=[([row(3),row(4)],[row(1),row(2),row(3)]),([row(0)],[row(1)]),([row(100)],[])]
    assert gaps(groups)==(Fraction(2,3),)*2
    with pytest.raises(ValueError,match='empty matrix'):
        gaps(groups[2:])

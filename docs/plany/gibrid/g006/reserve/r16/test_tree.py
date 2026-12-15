"""R16-B_FAST: only artificial inputs, no archive paths or reads."""
from copy import deepcopy
from decimal import Decimal,localcontext
from fractions import Fraction
from test_within_fix import fixture,direct
from within_tree import name_within_tree
from within_fix import name_within
from rational_sum import tree_sum


def test_tree_same_exact_intervals_as_sequential_synthetic():
    rows=fixture()
    old=name_within(rows,'W','R')
    new=name_within_tree(rows,'W','R')
    assert {k:v.bounds() for k,v in old.items()}=={k:v.bounds() for k,v in new.items()}


def test_tree_direct_decimal_per_name():
    rows=fixture()
    expected=direct(rows)
    actual=name_within_tree(rows,'W','R')
    for name,value in actual.items():
        assert value.lo < expected[name] < value.hi


def test_tree_zero_and_scale():
    rows=fixture()
    for r in rows:r['R']=r['W']*2
    assert all(v.sign()==0 for v in name_within_tree(rows,'W','R').values())
    rows=fixture()
    a=name_within_tree(rows,'W','R')
    b=name_within_tree([dict(r,y=r['y']*16,W=r['W']*16,R=r['R']*16) for r in rows],'W','R')
    assert {k:v.bounds() for k,v in a.items()}=={k:v.bounds() for k,v in b.items()}


def test_tree_large_exact_rational_shape():
    # Synthetic denominators; no market values or choice of output signs.
    terms=[Fraction((-1)**i*(i+3),2**(31+i)-1) for i in range(25)]
    result=tree_sum(terms)
    expected=sum(terms,Fraction(0))
    assert result.numerator==expected.numerator
    assert result.denominator==expected.denominator

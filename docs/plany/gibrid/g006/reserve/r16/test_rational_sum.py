"""Synthetic exact identities, no timings on historical inputs."""
from fractions import Fraction
from math import gcd
from random import Random
from rational_sum import add,tree_sum


def test_exact_random_rationals():
    rng=Random(1603)
    for _ in range(2000):
        a=Fraction(rng.randrange(-2**120,2**120),rng.randrange(1,2**120))
        b=Fraction(rng.randrange(-2**120,2**120),rng.randrange(1,2**120))
        c=add(a,b)
        assert c==a+b
        assert c.denominator>0
        assert gcd(c.numerator,c.denominator)==1
        assert c.numerator*a.denominator*b.denominator==(a.numerator*b.denominator+b.numerator*a.denominator)*c.denominator


def test_zero_shared_and_large_denominators():
    for a,b in ((Fraction(0),Fraction(0)),(Fraction(2,7),Fraction(-2,7)),
                (Fraction(-17,3003),Fraction(19,1001)),
                (Fraction(3,2**2048-1),Fraction(5,2**1024-1))):
        assert add(a,b)==a+b
    assert add(Fraction(3,7),Fraction(-3,7)).denominator==1


def test_tree_matches_original_order_exactly():
    rng=Random(1604)
    data=[Fraction(rng.randrange(-1000,1000),rng.randrange(1,10**9)) for _ in range(101)]
    assert tree_sum(data)==sum(data,Fraction(0))
    assert tree_sum([])==0 and tree_sum(data[:1])==data[0]
    result=Fraction(0)
    for item in data:result=add(result,item)
    assert result==sum(data,Fraction(0))

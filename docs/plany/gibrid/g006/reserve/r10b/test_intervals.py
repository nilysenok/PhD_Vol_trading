"""Synthetic R10B checks against exact Fractions and Decimal80; no data I/O."""
from decimal import Decimal,localcontext
from fractions import Fraction
import numpy as np
import pytest
import intervals as i


def dec(x):return Decimal.from_float(float(x))


def contains(result,exact):
    assert dec(result.lo)<=exact<=dec(result.hi),(result,exact)


def test_environment_and_exact_arithmetic_enclosures():
    i.check_environment();rng=np.random.default_rng(10)
    for _ in range(120):
        a,b=rng.uniform(-10,10,2)
        x,y=Fraction.from_float(float(a)),Fraction.from_float(float(b))
        for result,exact in [(i.add(a,b),x+y),(i.sub(a,b),x-y),(i.mul(a,b),x*y),(i.div(a,b),x/y)]:
            assert Fraction.from_float(float(result.lo))<=exact<=Fraction.from_float(float(result.hi))
    tiny=np.nextafter(0.,1.)
    for a,b in [(tiny,.5),(-tiny,.5),(tiny,3.),(-tiny,3.)]:
        result=i.mul(a,b);exact=Fraction.from_float(a)*Fraction.from_float(b)
        assert Fraction.from_float(float(result.lo))<=exact<=Fraction.from_float(float(result.hi))


def test_nonpoint_arithmetic_and_square_across_zero():
    a=i.Interval(-2.,3.);b=i.Interval(4.,5.)
    for result,exact in [(i.add(a,b),(2.,8.)),(i.sub(a,b),(-7.,-1.)),(i.mul(a,b),(-10.,15.)),(i.div(a,b),(-.5,.75))]:
        assert result.lo<=exact[0] and result.hi>=exact[1]
    result=i.square(i.Interval(-.2,.1));assert result.lo==0 and result.hi>=.04
    result=i.square(i.Interval(-.3,-.2));assert result.lo<=.04 and result.hi>=.09
    assert i.square(0.).lo==i.square(0.).hi==0.


def test_logarithms_decimal80_full_binary64_domain():
    rng=np.random.default_rng(11)
    values=np.r_[np.nextafter(0.,1.),np.finfo(float).tiny,np.finfo(float).max,
        .5,1.,2.,np.nextafter(1.,0.),np.nextafter(1.,2.),1.e-300,1.e300,
        np.ldexp(rng.uniform(1,2,70),rng.integers(-1000,1000,70))]
    result=i.log_point(values)
    with localcontext() as context:
        context.prec=80
        contains(i.LN2,Decimal(2).ln())
        for n,value in enumerate(values):contains(i.Interval(result.lo[n],result.hi[n]),dec(value).ln())
    exact_one=i.log_point(1.);assert exact_one.lo==exact_one.hi==0.
    for k in (-1000,-100,-1,0,1,100,1000):
        r=i.log_point(np.ldexp(1.,k));assert r.lo<=r.hi


def test_ratio_and_log_square_without_overflowing_price_ratio():
    tiny=np.nextafter(0.,1.);large=np.finfo(float).max
    a=np.array([large,tiny,1.,2.,.5,np.nextafter(1.,2.)])
    b=np.array([tiny,large,1.,.5,2.,np.nextafter(1.,0.)])
    result=i.log_ratio(a,b);squared=i.log_square(a,b)
    with localcontext() as context:
        context.prec=80
        for k in range(len(a)):
            value=dec(a[k]).ln()-dec(b[k]).ln()
            contains(i.Interval(result.lo[k],result.hi[k]),value)
            contains(i.Interval(squared.lo[k],squared.hi[k]),value*value)
    assert result.lo[2]==result.hi[2]==squared.lo[2]==squared.hi[2]==0.
    negative=i.log_ratio(.25,2.);positive=i.log_ratio(2.,.25)
    assert negative.lo<=-positive.hi and negative.hi>=-positive.lo


def test_qlike_decimal80_near_one_and_underflowing_ratio():
    a=np.array([1.,np.nextafter(1.,2.),np.nextafter(1.,0.),.1,10.,np.nextafter(0.,1.),np.nextafter(0.,1.)])
    b=np.array([1.,1.,1.,10.,.1,1.,np.finfo(float).max])
    result=i.qlike(a,b)
    with localcontext() as context:
        context.prec=80
        for k in range(len(a)):
            ratio=dec(a[k])/dec(b[k]);exact=ratio-1-(dec(a[k]).ln()-dec(b[k]).ln())
            contains(i.Interval(result.lo[k],result.hi[k]),exact)
    assert result.lo[0]==result.hi[0]==0. and (result.lo>=0).all()
    same=i.qlike(np.array([1.,np.finfo(float).max]),np.array([1.,np.finfo(float).max]))
    np.testing.assert_array_equal(same.lo,0.);np.testing.assert_array_equal(same.hi,0.)


def test_directed_column_sum_252_rows_and_minimum():
    rng=np.random.default_rng(12);a=np.exp(rng.uniform(-3,3,(252,5)));b=np.exp(rng.uniform(-3,3,(252,5)))
    result=i.sum_columns(i.qlike(a,b))
    with localcontext() as context:
        context.prec=80
        for k in range(5):
            exact=sum((dec(y)/dec(f)-1-dec(y).ln()+dec(f).ln() for y,f in zip(a[:,k],b[:,k])),Decimal(0))
            contains(i.Interval(result.lo[k],result.hi[k]),exact)
    zeros=i.sum_columns(i.point(np.zeros((252,3))));np.testing.assert_array_equal(zeros.lo,0.);np.testing.assert_array_equal(zeros.hi,0.)
    mixed=i.sum_columns(i.point(np.column_stack([np.zeros(252),np.ones(252)])))
    assert mixed.lo[0]==mixed.hi[0]==0.
    empty=i.sum_columns(i.point(np.zeros((0,3))));np.testing.assert_array_equal(empty.lo,0.)
    minimum=i.minimum(i.Interval([.2,.1,.3],[.4,.5,.31]))
    assert minimum.lo==.1 and minimum.hi==.31
    for point in [[.2,.5,.31],[.4,.1,.3],[.3,.4,.305]]:assert minimum.lo<=min(point)<=minimum.hi
    with pytest.raises(ValueError):i.sum_columns(i.point(np.zeros((253,2))))


def test_invalid_inputs_and_conservative_overflow_stop():
    for value in [0.,-1.,np.nan,np.inf,-np.inf]:
        with pytest.raises(ValueError):i.log_point(value)
        with pytest.raises(ValueError):i.qlike(value,1.)
        with pytest.raises(ValueError):i.log_square(1.,value)
    with pytest.raises(ValueError):i.Interval(2.,1.)
    with pytest.raises(ZeroDivisionError):i.div(1.,i.Interval(-1.,1.))
    with pytest.raises((OverflowError,FloatingPointError)):i.mul(np.finfo(float).max,2.)
    with pytest.raises((OverflowError,FloatingPointError)):i.qlike(np.finfo(float).max,np.nextafter(0.,1.))
    with pytest.raises(ValueError):i.minimum(i.point(np.zeros((1,0))))


def test_exact_identity_broadcast_shapes_and_immutable_endpoints():
    for result in [i.add(np.zeros((3,2)),2.),i.add(2.,np.zeros((3,2))),
                   i.sub(2.,np.zeros((3,2))),i.mul(np.ones((3,2)),2.),
                   i.mul(2.,np.ones((3,2))),i.div(2.,np.ones((3,2)))]:
        assert result.lo.shape==(3,2) and result.hi.shape==(3,2)
        np.testing.assert_array_equal(result.lo,2.);np.testing.assert_array_equal(result.hi,2.)
    source=np.array([1.,2.]);result=i.point(source);source[:]=99.
    np.testing.assert_array_equal(result.lo,[1.,2.])
    with pytest.raises(ValueError):result.lo[0]=100.

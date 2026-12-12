"""Independent known vectors and semantic mutants, no real financial data."""
import numpy as np
import pytest
import oracle45 as O
from fixtures45 import close_from_losses
from adapter45 import module


@pytest.fixture
def S():return module('cel_sel45')


def test_own_oracle_analytical_tail_and_overlap_known_answers():
    for w in (42,63,84):
        concentrated=close_from_losses([.02]*3+[0.]*(w-3))
        dispersed=close_from_losses([.005]*12+[0.]*(w-12))
        assert O.tail(concentrated,w)[-1]==pytest.approx(1.,abs=1e-12)
        assert O.tail(dispersed,w)[-1]==pytest.approx(.25,abs=1e-12)
        assert O.tail(np.ones(w+1)*100,w)[-1]==0.
    for w in (10,20):
        low=100+np.arange(w+1)%2
        assert O.overlap(low+3,low,w)[-1]==.5
        assert O.overlap(low+7,low,w)[-1]==.75
        assert O.overlap(np.ones(w+1)*100,np.ones(w+1)*100,w)[-1]==1.


def assert_tail_known(S,w):
    close=close_from_losses([.005]*12+[0.]*(w-12))
    got=S.tail_concentration(close,w)
    assert np.isnan(got[:w]).all()
    assert got[w]==pytest.approx(.25,abs=1e-12)
    assert np.allclose(got,O.tail(close,w),rtol=0,atol=1e-12,equal_nan=True)


@pytest.mark.parametrize('w',[42,63,84])
def test_tail_matches_own_scalar_sort_full_history(S,w):assert_tail_known(S,w)


@pytest.mark.parametrize('w',[42,63,84])
def test_tail_zero_total_and_same_total_different_concentration(S,w):
    first=close_from_losses([.02]*3+[0.]*(w-3))
    second=close_from_losses([.005]*12+[0.]*(w-12))
    assert S.tail_concentration(first,w)[-1]==pytest.approx(1.,abs=1e-12)
    assert S.tail_concentration(second,w)[-1]==pytest.approx(.25,abs=1e-12)
    assert S.tail_concentration(np.full(w+1,100.),w)[-1]==0.


def assert_bad_tail_pair_unknown(S,w=42):
    close=np.linspace(100,102,w+20);valid=np.ones(len(close)-1,bool);valid[20]=False
    got=S.tail_concentration(close,w,return_valid=valid)
    expected=O.tail(close,w,valid)
    assert np.array_equal(np.isnan(got),np.isnan(expected))
    assert np.isnan(got[w]) and np.allclose(got,expected,rtol=0,atol=1e-12,equal_nan=True)


def test_one_invalid_tail_pair_does_not_trim_or_zero(S):assert_bad_tail_pair_unknown(S)


def assert_overlap_half(S,w=10):
    low=100+np.arange(w+1)%2;high=low+3
    got=S.overlap_feature(high,low,w)
    assert np.isnan(got[:w]).all() and got[-1]==.5
    assert np.allclose(got,O.overlap(high,low,w),rtol=0,atol=1e-12,equal_nan=True)


@pytest.mark.parametrize('w',[10,20])
def test_overlap_half_matches_own_ranges(S,w):assert_overlap_half(S,w)


@pytest.mark.parametrize('w',[10,20])
def test_overlap_flat_identical_touch_and_disjoint(S,w):
    constant=np.full(w+1,100.)
    assert S.overlap_feature(constant,constant,w)[-1]==1.
    assert S.overlap_feature(constant+2,constant,w)[-1]==1.
    for shift in (1,2):
        low=100+(np.arange(w+1)%2)*shift
        assert S.overlap_feature(low+1,low,w)[-1]==0.


@pytest.mark.parametrize('w',[10,20])
def test_invalid_overlap_pair_makes_full_window_unknown(S,w):
    low=100+np.arange(w+8)%2;high=low+3;valid=np.ones(len(low)-1,bool);valid[4]=False
    got=S.overlap_feature(high,low,w,pair_valid=valid)
    expected=O.overlap(high,low,w,valid)
    assert np.allclose(got,expected,rtol=0,atol=1e-12,equal_nan=True)
    assert np.isnan(got[w])


@pytest.mark.parametrize('bad',[np.nan,np.inf,0.,-1.])
def test_bad_prices_fail_closed(S,bad):
    c=np.ones(90)*100;c[10]=bad
    with pytest.raises(ValueError):S.tail_concentration(c,42)
    with pytest.raises(ValueError):S.overlap_feature(c+1,c,10)


def test_bad_range_and_pair_shapes_fail_closed(S):
    with pytest.raises(ValueError):S.overlap_feature(np.ones(30),np.ones(30)*2,10)
    with pytest.raises(ValueError):S.tail_concentration(np.ones(90),42,return_valid=np.ones(90,bool))
    with pytest.raises(ValueError):S.overlap_feature(np.ones(30),np.ones(30),10,pair_valid=np.ones(30,bool))


def test_mutant_top2_losses_detected_by_analytical_answer(S,monkeypatch):
    monkeypatch.setattr(S,'tail_concentration',lambda c,w,**kw:O.tail(c,w)*2/3)
    with pytest.raises(AssertionError):assert_tail_known(S,42)


def test_mutant_bad_pair_zero_or_trim_detected(S,monkeypatch):
    monkeypatch.setattr(S,'tail_concentration',lambda c,w,**kw:O.tail(c,w))
    with pytest.raises(AssertionError):assert_bad_tail_pair_unknown(S)


def test_mutant_overlap_sumwidth_denominator_detected(S,monkeypatch):
    monkeypatch.setattr(S,'overlap_feature',lambda h,l,w,**kw:O.overlap(h,l,w)*2/3)
    with pytest.raises(AssertionError):assert_overlap_half(S)

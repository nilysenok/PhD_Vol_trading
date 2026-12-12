"""Independent scalar cases, numerical degeneracies and semantic mutants."""
import numpy as np
import pytest
import oracle46 as O
from fixtures46 import close_from_returns,gap_body_prices
from adapter46 import module
@pytest.fixture
def S():return module('cel_sel46')

def test_own_oracle_known_answers_before_producer():
 assert O.correlation_returns([1,2,3,4])==1
 assert O.correlation_returns([1,2,1,2])==-1
 assert np.isnan(O.correlation_returns([1,1,1,1]))
 assert np.isnan(O.correlation_returns([1,1,1,2]))
 for r,expected in [([1,-1],.5),([1,-2],.8),([1,2],0),([-1,-2],1),([0,0],.5)]:assert O.downside_returns(r)==expected
 with pytest.raises(ValueError):O.downside_returns([1e-300])
 o,c=gap_body_prices([(.01,.01),(.01,-.01),(0,-.01),(-.01,.01)])
 assert O.disagreement(o,c,4)[-1]==.5

@pytest.mark.parametrize('w',[20,60])
def test_lag1_own_centering_and_Wminus1_pairs(S,w):
 c=close_from_returns(np.linspace(.001,.01,w))
 got=S.lag1_corr(c,w)
 assert np.isnan(got[:w]).all() and got[-1]==pytest.approx(1.,abs=1e-12)
 assert np.allclose(got,O.lag1(c,w),rtol=0,atol=1e-12,equal_nan=True)
 c=close_from_returns(np.tile([.001,.002],w//2))
 assert S.lag1_corr(c,w)[-1]==pytest.approx(-1.,abs=1e-12)

@pytest.mark.parametrize('w',[20,60])
def test_constant_A_is_unknown_not_zero_or_one(S,w):
 assert np.isnan(S.lag1_corr(np.ones(w+1)*100,w)).all()

@pytest.mark.parametrize('w',[20,60])
def test_downside_quadratic_not_first_moment_and_flat_known(S,w):
 c=close_from_returns(np.tile([.001,-.002],w//2))
 assert S.downside_square(c,w)[-1]==pytest.approx(.8,abs=1e-12)
 assert S.downside_square(np.ones(w+1)*100,w)[-1]==.5
 assert S.downside_square(close_from_returns(np.ones(w)*.001),w)[-1]==0
 assert S.downside_square(close_from_returns(-np.ones(w)*.001),w)[-1]==1

@pytest.mark.parametrize('w',[20,40])
def test_C_gap_body_signs_include_zero_denominator_W(S,w):
 o,c=gap_body_prices([(.01,.01),(.01,-.01),(0,-.01),(-.01,.01)]*(w//4))
 got=S.gap_body_disagreement(o,c,w)
 assert np.isnan(got[:w]).all() and got[-1]==.5
 assert np.allclose(got,O.disagreement(o,c,w),rtol=0,atol=1e-12,equal_nan=True)
 assert S.gap_body_disagreement(np.ones(w+1)*100,np.ones(w+1)*100,w)[-1]==0

@pytest.mark.parametrize('kind',['A','B','Cgap','Cbody'])
def test_one_invalid_pair_keeps_window_unknown_not_trimmed(S,kind):
 w=20;r=np.tile([.001,-.002],15);c=close_from_returns(r);mask=np.ones(len(c)-1,bool);mask[9]=False
 if kind=='A':got=S.lag1_corr(c,w,return_valid=mask);want=O.lag1(c,w,mask)
 elif kind=='B':got=S.downside_square(c,w,return_valid=mask);want=O.downside(c,w,mask)
 else:
  o,c=gap_body_prices([(.01,-.01)]*30)
  kw={'gap_valid':mask} if kind=='Cgap' else {'intra_valid':mask}
  got=S.gap_body_disagreement(o,c,w,**kw);want=O.disagreement(o,c,w,**kw)
 assert np.isnan(got[w]) and np.allclose(got,want,rtol=0,atol=1e-12,equal_nan=True)

@pytest.mark.parametrize('bad',[np.nan,np.inf,0,-1])
def test_invalid_prices_error_even_flat_or_invalid_pair(S,bad):
 c=np.ones(70)*100;c[8]=bad
 with pytest.raises(ValueError):S.lag1_corr(c,20)
 with pytest.raises(ValueError):S.downside_square(c,20)
 with pytest.raises(ValueError):S.gap_body_disagreement(c,np.ones(70)*100,20)

def test_malformed_shapes_error(S):
 with pytest.raises(ValueError):S.lag1_corr(np.ones(70),20,return_valid=np.ones(70,bool))
 with pytest.raises(ValueError):S.gap_body_disagreement(np.ones(70),np.ones(71),20)
 with pytest.raises(ValueError):S.gap_body_disagreement(np.ones(70),np.ones(70),20,intra_valid=np.ones(70,bool))

def test_positive_common_price_scale_invariance(S):
 c=close_from_returns(np.sin(np.arange(90))*.01);o=c*.999
 for fn,args in [(S.lag1_corr,(c,20)),(S.downside_square,(c,20)),(S.gap_body_disagreement,(o,c,20))]:
  scaled=tuple(v*17 if isinstance(v,np.ndarray) else v for v in args)
  assert np.allclose(fn(*args),fn(*scaled),rtol=0,atol=1e-11,equal_nan=True)

def assert_quadratic(S):
 c=close_from_returns([.001,-.002]*10)
 assert S.downside_square(c,20)[-1]==pytest.approx(.8,abs=1e-12)
def test_mutant_first_moment_downside_detected(S,monkeypatch):
 monkeypatch.setattr(S,'downside_square',lambda *a,**k:np.r_[np.full(20,np.nan),2/3])
 with pytest.raises(AssertionError):assert_quadratic(S)
def test_mutant_constant_rho_zero_detected(S,monkeypatch):
 monkeypatch.setattr(S,'lag1_corr',lambda c,w,**kw:np.zeros(len(c)))
 with pytest.raises(AssertionError):assert np.isnan(S.lag1_corr(np.ones(21)*100,20)[-1])
def test_mutant_C_drop_zero_day_detected(S,monkeypatch):
 monkeypatch.setattr(S,'gap_body_disagreement',lambda *a,**k:np.r_[np.full(20,np.nan),2/3])
 o,c=gap_body_prices([(.01,.01),(.01,-.01),(0,-.01),(-.01,.01)]*5)
 with pytest.raises(AssertionError):assert S.gap_body_disagreement(o,c,20)[-1]==.5

def test_known_valid_prices_with_nonfinite_ratio_fail_not_unknown(S):
 c=np.array([1e300,1e-300,1e300])
 with pytest.raises(ValueError):S.lag1_corr(c,2)
 with pytest.raises(ValueError):S.downside_square(c,1)
 with pytest.raises(ValueError):S.gap_body_disagreement(np.array([1.,1e300,1.]),np.array([1e-300,1.,1.]),1)

def test_mutant_lagW_or_price_correlation_detected(S,monkeypatch):
 c=close_from_returns([.001,.002]*10)
 monkeypatch.setattr(S,'lag1_corr',lambda c,w,**kw:np.ones(len(c)))
 with pytest.raises(AssertionError):assert S.lag1_corr(c,20)[-1]==pytest.approx(-1.,abs=1e-12)

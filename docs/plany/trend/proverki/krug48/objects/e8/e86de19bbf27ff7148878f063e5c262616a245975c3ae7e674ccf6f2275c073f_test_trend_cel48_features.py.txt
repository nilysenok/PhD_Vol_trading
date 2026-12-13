"""Card-FIRST comparisons against public48 scalar state APIs; synthetic only."""
from copy import deepcopy
import numpy as np
import pytest
import oracle48 as O
import fixtures48 as X
from adapter48 import module,source_frozen
@pytest.fixture
def S():return module('cel_sel48')

def aligned_c(args):
 k=np.asarray(args['daily_index']);values=args['rsi']
 now=np.asarray([np.nan if j<0 or values[j] is None else values[j] for j in k],float)
 prev=np.asarray([np.nan if j<1 or values[j-1] is None else values[j-1] for j in k],float)
 return dict(days=args['h4days'],keys=args['keys'],rsi=now,rsi_previous=prev,
  eligible=np.asarray(args['seat'],bool),entry_gate=np.asarray([v is not None and bool(v) for v in args['entry_gate']],bool),q=args['q'],unknown_unit=np.isnan(now))

@pytest.mark.parametrize('alpha',[1/3,2/3,.5])
def test_affine_exact_native_order_equalbooks_and_no_17_roundtrip(S,alpha):
 n1=np.array([17/3,8.5,0.]);n2=np.array([17/6,0.,8.5])
 want=O.affine(n1,n2,alpha);got=S.affine_native48(n1,n2,alpha)
 assert got.dtype==np.float64 and np.array_equal(got.view(np.uint64),want.view(np.uint64))
 assert np.array_equal(S.affine_native48(n1,n1,alpha).view(np.uint64),n1.view(np.uint64))
 if alpha==1/3:assert not np.array_equal(((1-alpha)*n1+alpha*n1).view(np.uint64),n1.view(np.uint64))

@pytest.mark.parametrize('alpha',[0.,1.])
def test_endpoint_fixture_copies_no_additional_trials(S,alpha):
 a=np.array([8.5]);b=np.array([17/6]);got=S.affine_native48(a,b,alpha);want=a if alpha==0 else b
 assert np.array_equal(got.view(np.uint64),want.view(np.uint64)) and not np.shares_memory(got,want)

@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf])
def test_affine_nonfinite_is_error_not_normalization(S,bad):
 with pytest.raises(ValueError):S.affine_native48(np.array([bad]),np.array([1.]),.5)


def test_MA_knownanswer_persistent_not_crossing_only(S):
 got,why=S.ma_phase(X.MA_CLOSED,2,2);want=O.ma_phase(X.MA_CLOSED,2,2)
 assert got.dtype.kind=='b' and np.array_equal(got,want['raw'])
 assert len(why)==len(got)


def test_MA_equal_known_state_and_unknown_not_imputed(S):
 for close in ([1,2,3,4,1],[2]*6):
  raw,_=S.ma_phase(np.asarray(close,float),2,2);assert np.array_equal(raw,O.ma_phase(close,2,2)['raw'])
 close=np.array([2,2,2,2,2,1.]);valid=np.ones(6,bool);valid[3]=False
 masks=np.ones((6,6),bool);masks[3,0]=False
 raw,why=S.ma_phase(close,2,2,valid)
 assert np.array_equal(raw,O.ma_phase(close,2,2,masks)['raw'])
 assert str(why[3]) and not raw[3:5].any()


def test_MA_unknown_needed_exit_typed_proof(S):
 c=np.array([1,2,3,4,5,6.]);v=np.ones(6,bool);v[4]=False
 with pytest.raises(S.UnitRefusal48) as error:S.ma_phase(c,2,2,v)
 r=error.value.record;assert r['code']=='ma_exit_unknown' and r['needed'] is True
 assert r['evidence']['was_holding'] is True and r['evidence']['bar_index']==4
 assert r['evidence']['comparison_unknown'] is True
 S.validate_refusal48(r)

@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf,0.,-1.])
def test_MA_invalid_price_ordinary_error_not_unitblocked(S,bad):
 c=X.MA_CLOSED.copy();c[4]=bad
 with pytest.raises(ValueError) as error:S.ma_phase(c,2,2)
 assert not isinstance(error.value,S.UnitRefusal48)

@pytest.mark.parametrize('bad',[np.ones(10),np.full(10,np.nan),np.array(['True']*10)])
def test_MA_strict_bool_validity_rejects_truthy_or_nan(S,bad):
 with pytest.raises(ValueError):S.ma_phase(X.MA_CLOSED,2,2,bad)


def test_finite_RSI_knownanswer_not_Wilder_and_flat_known50(S):
 close=X.closes_from_returns(X.RSI_RETURNS);got,why=S.rsi_values(close,2);want=O.finite_rsi(close,2)
 assert np.isnan(got[:2]).all();np.testing.assert_allclose(got[2:],want[2:],rtol=0,atol=1e-11)
 flat,_=S.rsi_values(np.full(4,100.),2);assert np.isnan(flat[:2]).all() and np.array_equal(flat[2:],[50,50])


def test_RSI_used_pair_UNKNOWN_not50_recovery(S):
 close=np.full(4,100.);valid=np.array([False,True,True]);got,_=S.rsi_values(close,2,valid)
 assert np.isnan(got[:3]).all() and got[3]==50.


def test_RSI_phase_firstevent_timer_own_sessions_and_no_currentD(S):
 args=X.phase_clock();raw,why=S.rsi_phase(**aligned_c(args));assert np.array_equal(raw,O.rsi_phase(**args)['raw'])
 assert raw[:10].all() and not raw[10:].any()
 for end in (1,3,7,10,len(raw)):
  pure=aligned_c(args);pure={k:(v[:end] if isinstance(v,np.ndarray) else v) for k,v in pure.items()}
  prior,_=S.rsi_phase(**pure);assert np.array_equal(prior,raw[:end])

@pytest.mark.parametrize('missing',['seat','gate'])
def test_RSI_firstentry_discard_not_pending_or_stale(S,missing):
 args=X.phase_clock()
 if missing=='seat':args['seat'][0]=False
 else:args['entry_gate'][0]=False
 raw,_=S.rsi_phase(**aligned_c(args));assert not raw.any()

@pytest.mark.parametrize('priority',['timer','seat'])
def test_RSI_knownexit_does_not_consume_unknown_indicator(S,priority):
 args=X.phase_clock();args['rsi'][6 if priority=='timer' else 2]=None
 if priority=='seat':args['seat'][2]=False
 raw,_=S.rsi_phase(**aligned_c(args));assert np.array_equal(raw,O.rsi_phase(**args)['raw'])


def test_RSI_needed_unit_unknown_exit_is_typed_refusal(S):
 args=X.phase_clock();args['rsi'][2]=None
 with pytest.raises(S.UnitRefusal48) as error:S.rsi_phase(**aligned_c(args))
 r=error.value.record;assert r['code']=='rsi_exit_unknown' and r['needed'] is True
 ev=r['evidence'];assert ev['was_holding'] is True and ev['first_event'] is True and ev['seat_ok'] is True and ev['timer_age']==1
 S.validate_refusal48(r)


def test_RSI_no_samekey_exit_reentry_and_entry_gate_not_exit_mask(S):
 args=X.phase_clock();args['rsi']=[30,5,20,20,20,30,5];args['entry_gate'][1:]=[False]*11
 raw,_=S.rsi_phase(**aligned_c(args));assert np.array_equal(raw,X.EXPECTED_TIMER)

@pytest.mark.parametrize('bad',[np.full(12,np.nan),np.ones(12),np.array(['False']*12)])
def test_RSI_phase_strict_flags_rejects_nan_and_strings(S,bad):
 args=aligned_c(X.phase_clock());args['eligible']=bad
 with pytest.raises(ValueError):S.rsi_phase(**args)


def test_completedD_mapping_excludes_current_and_MA_future_mutation(S):
 days=np.array(['2017-01-02','2017-01-03','2017-01-06'],dtype='datetime64[D]')
 assert O.completed_daily(days,days).tolist()==[-1,0,1]
 original,_=S.ma_phase(X.MA_CLOSED,2,2);changed,_=S.ma_phase(np.r_[X.MA_CLOSED,1e9,1e-9],2,2)
 assert np.array_equal(original,changed[:len(original)])


def test_RSI_held_history_disappearing_is_ordinary_abort_not_fake_hold(S):
 args=X.phase_clock();args['rsi'][2]=None;aligned=aligned_c(args);aligned['unknown_unit'][:]=False
 with pytest.raises(ValueError) as error:S.rsi_phase(**aligned)
 assert not isinstance(error.value,S.UnitRefusal48)

@pytest.mark.parametrize('which',['not_held','not_unknown','not_needed','nan_needed','foreign_code'])
def test_refusal_status_label_without_actual_needed_flags_rejected(S,which):
 c=np.arange(1.,6.);v=np.ones(5,bool);v[4]=False
 with pytest.raises(S.UnitRefusal48) as error:S.ma_phase(c,2,2,v)
 bad=deepcopy(error.value.record)
 if which=='not_held':bad['evidence']['was_holding']=False
 elif which=='not_unknown':bad['evidence']['comparison_unknown']=False
 elif which=='not_needed':bad['needed']=False
 elif which=='nan_needed':bad['needed']=np.nan
 else:bad['code']='generic_schema_error'
 with pytest.raises(ValueError):S.validate_refusal48(bad)

@pytest.mark.parametrize('constant',[.1,1.1,123.45])
def test_exact_constant_MA_identity_never_opens_knownflat(S,constant):
 c=np.full(120,constant,np.float64);raw,why=S.ma_phase(c,20,3)
 assert not raw.any(),'exact equal fast/slow constant means cannot create a phase'


# Honest postdata RSI-range regression after failed native48 (9 starts/8 completes).
@pytest.mark.parametrize('width,close',[(2,[1.,1.01,1.05]),(3,[1.,1.001,1.01,1.05])])
def test_own_rsi_positive_endpoint_exact100(width,close):
    value=O.finite_rsi(close,width)[-1]
    assert value==100.,(value,value.hex())
    assert 0.<=value<=100.

@pytest.mark.parametrize('width,close',[(2,[1.,1.01,1.05]),(3,[1.,1.001,1.01,1.05])])
def test_public_rsi_positive_endpoint_exact100(width,close):
    S=module('cel_sel48')
    values,_=S.rsi_values(np.asarray(close,float),width)
    value=float(values[-1])
    assert value==100.,(value,value.hex())
    assert 0.<=value<=100.

@pytest.mark.parametrize('which',['own','public'])
@pytest.mark.parametrize('close,expected',[( [1.,1.,1.],50.),([1.05,1.01,1.],0.),([1.,np.e,1.],50.),([1.,np.e,np.exp(-3.)],20.),([1.,np.e,np.exp(-8.)],10.)])
def test_exact_endpoints_flat_and_cutler_thresholds(which,close,expected):
    value=(O.finite_rsi(close,2)[-1] if which=='own' else module('cel_sel48').rsi_values(np.asarray(close,float),2)[0][-1])
    assert value==expected
    assert 0.<=value<=100.

@pytest.mark.parametrize('which',['own','public'])
def test_tiny_loss_with_denominator_rounding_to_gain_stays_in_range(which):
    close=[1.,1000.,np.nextafter(1000.,0.)]
    rr=np.log(np.asarray(close[1:])/close[:-1]);gain=float(rr[0]);loss=float(-rr[1])
    assert gain>0 and loss>0 and gain+loss==gain
    value=(O.finite_rsi(close,2)[-1] if which=='own' else module('cel_sel48').rsi_values(np.asarray(close,float),2)[0][-1])
    assert value==100. and 0.<=value<=100.

@pytest.mark.parametrize('which',['own','public'])
@pytest.mark.parametrize('loss,expected_below',[(4.1,True),(3.9,False)])
def test_mixed_ordinary_cases_keep_threshold_side(which,loss,expected_below):
    close=[1.,np.e,np.exp(1.-loss)]
    value=(O.finite_rsi(close,2)[-1] if which=='own' else module('cel_sel48').rsi_values(np.asarray(close,float),2)[0][-1])
    assert 0.<=value<=100.
    assert (value<20.) is expected_below if which=='own' else bool(value<20.)==expected_below

@pytest.mark.parametrize('which',['own','public'])
def test_invalid_used_pair_is_unknown_never_flat50(which):
    close=np.ones(3);valid=np.array([True,False])
    if which=='own':assert O.finite_rsi(close,2,valid)[-1] is None
    else:assert np.isnan(module('cel_sel48').rsi_values(close,2,valid)[0][-1])

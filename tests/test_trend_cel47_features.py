"""Independent state-machine known answers and measured semantic mutants."""
import numpy as np
import pytest
import oracle47 as O
from fixtures47 import repeated_session_fixture
from adapter47 import module
@pytest.fixture
def S():return module('cel_sel47')

def test_own_first_known_answers_runtime_no_producer():
 for counts,q,want in [([0,2,1,0],2,[0,1,1,0]),([0,2,1,0],3,[0,0,0,0]),([0,3,1,0],3,[0,1,1,0])]:
  votes=[[j<k for j in range(3)] for k in counts]
  assert list(O.voter(votes,q,[True]*4)[0].astype(int))==want
 assert O.setup([4,3,2,3],2)[-1] and not O.setup([4,3,3,4],2)[-1]
 k,d,j=repeated_session_fixture();n=len(k);yes=[True]*n
 assert list(O.pullback(k,d,j,yes,yes,yes,yes,yes,1)['raw'])==[1,1,1,0,0,1,1,0]
 assert list(O.pullback(k,d,j,yes,yes,yes,yes,yes,3)['raw'])==[1,1,1,1,1,1,1,0]
 assert O.money([100,110,110],[100,110,110],[1,1,0])['cost'][1]==.0005

@pytest.mark.parametrize('k',[6,11])
@pytest.mark.parametrize('e',[1,2])
def test_staggered_online_observed_sessions_parity_and_prefix(S,k,e):
 days=np.r_[np.datetime64('1970-01-02')+np.arange(12).astype('timedelta64[D]')*2,np.datetime64('1970-02-02')+np.arange(7).astype('timedelta64[D]')*2,np.datetime64('1970-03-02')+np.arange(12).astype('timedelta64[D]')*2]
 expected=O.calendar_events(days,k,e)[1]
 assert np.array_equal(S.calendar_events(days,k,e),expected)
 for end in (4,8,15,21,len(days)):
  assert np.array_equal(S.calendar_events(days[:end],k,e),expected[:end])
 # A short month simply lacks its K event; no access to future month length.
 if k==11:assert not expected[12:19].any()

@pytest.mark.parametrize('n',[10,20])
def test_daily_channel_completed_state_strict_equality_warmup_and_unknown_memory(S,n):
 c=np.r_[np.full(n,9.),11.,10.,9.,7.];h=np.maximum(c,10.);l=np.minimum(c,8.)
 valid=np.ones(len(c),bool);valid[n+1]=False
 want,_=O.daily_channel(h,l,c,n,valid)
 got,why=S.daily_donchian(h,l,c,n,comparison_valid=valid)
 expected=np.array([-1 if v is None else int(v) for v in want],np.int8)
 assert np.array_equal(got,expected) and list(got[-4:])==[1,-1,-1,0]
 equal=np.r_[np.full(n,9.),10.]
 state,_=S.daily_donchian(np.full(n+1,10.),np.full(n+1,8.),equal,n)
 assert not state.any(), 'equality may not create entry'

@pytest.mark.parametrize('q',[2,3])
def test_vote_quorum_entry_and_hold_until_actual_zero(S,q):
 counts=[0,2,1,0,3,1,0];v=np.array([[j<k for j in range(3)] for k in counts],np.int8)
 want=O.voter([[bool(x) for x in row] for row in v],q,[True]*len(v))[0]
 raw,why=S.vote_phase(v,q);assert np.array_equal(raw,want)
 assert raw[5] and not raw[6]

def test_unknown_vote_neededness_entry_skip_and_provable_hold(S):
 raw,why=S.vote_phase(np.array([[1,1,-1],[1,-1,0],[0,0,0]],np.int8),2)
 assert list(raw)==[1,1,0]
 raw,why=S.vote_phase(np.array([[1,1,-1]],np.int8),3)
 assert not raw[0] and 'unknown' in str(why).lower()

def test_unknown_required_exit_is_wholepoint_refusal_not_zero_or_hold(S):
 U=module('cel_unit44')
 with pytest.raises(U.UnitPricingError):S.vote_phase(np.array([[1,1,0],[0,-1,0]],np.int8),2)

@pytest.mark.parametrize('bad',[np.nan,np.inf,2,-2])
def test_malformed_vote_is_error(S,bad):
 v=np.zeros((3,3));v[1,2]=bad
 with pytest.raises(ValueError):S.vote_phase(v,2)

@pytest.mark.parametrize('n,c,yes',[(2,[4,3,2,3],True),(2,[4,3,3,4],False),(3,[5,4,3,2,3],True)])
def test_pullback_setup_exact_N_down_then_up_zero_not_down(S,n,c,yes):
 out,why=S.pullback_setup(np.asarray(c,float),n)
 assert bool(out[-1])==yes and not out[:n+1].any()
 invalid=np.ones(len(c)-1,bool);invalid[0]=False
 out,why=S.pullback_setup(np.asarray(c,float),n,pair_valid=invalid)
 assert not out[-1] and 'unit' in str(why).lower()

@pytest.mark.parametrize('t',[1,3])
def test_pullback_first_observed_H4_expiry_no_timer_reset_or_samekey_reentry(S,t):
 k,d,j=repeated_session_fixture();yes=np.ones(len(k),bool)
 got,why=S.pullback_phase(d,k,yes,yes,np.asarray(j,int),yes,t)
 # Own oracle expects actual bool setup; convert independently, no producer math.
 want=O.pullback(k,d,j,[True]*len(k),[True]*len(k),[True]*len(k),[True]*len(k),[True]*len(k),t)['raw']
 assert np.array_equal(got,want)
 assert list(got)==([1,1,1,0,0,1,1,0] if t==1 else [1,1,1,1,1,1,1,0])

@pytest.mark.parametrize('missing',['seat','STtoday','STyesterday'])
def test_pullback_missed_first_event_is_discard_not_pending(S,missing):
 k,d,j=repeated_session_fixture();n=len(k);st=np.ones(n,bool);eligible=st.copy();ok=st.copy()
 if missing=='seat':eligible[0]=False
 elif missing=='STtoday':st[0]=False
 else:ok[:3]=False
 got,why=S.pullback_phase(d,k,st,eligible,np.asarray(j,int),ok,3)
 assert not got[:3].any(), 'late first-session setup catchup'


def test_mutant_daily_majority_mask_detected(S,monkeypatch):
 monkeypatch.setattr(S,'vote_phase',lambda v,q:(v.sum(axis=1)>=q,np.full(len(v),'mutant')))
 raw,_=S.vote_phase(np.array([[1,1,0],[1,0,0],[0,0,0]]),2)
 with pytest.raises(AssertionError):assert list(raw)==[1,1,0]

def test_mutant_future_lastbar_timer_detected(S,monkeypatch):
 k,d,j=repeated_session_fixture();yes=np.ones(len(k),bool)
 monkeypatch.setattr(S,'pullback_phase',lambda *a,**kw:(np.array([1,1,1,1,0,1,1,0],bool),np.full(len(k),'late')))
 raw,_=S.pullback_phase(d,k,yes,yes,np.asarray(j),yes,1)
 with pytest.raises(AssertionError):assert list(raw)==[1,1,1,0,0,1,1,0]


@pytest.mark.parametrize('bad',[np.nan,np.inf,0.,-1.])
def test_daily_and_setup_invalid_prices_error_not_unknown(S,bad):
 c=np.ones(30)*10;c[4]=bad
 with pytest.raises(ValueError):S.daily_donchian(c+1,c-.5,c,10)
 with pytest.raises(ValueError):S.pullback_setup(c,2)


def test_online_calendar_invalid_dates_rejected(S):
 for days in (['2017-01-02','2017-01-02'],['2017-01-03','2017-01-02'],['2017-01-02','NaT']):
  with pytest.raises(ValueError):S.calendar_events(np.asarray(days,dtype='datetime64[D]'),6,1)

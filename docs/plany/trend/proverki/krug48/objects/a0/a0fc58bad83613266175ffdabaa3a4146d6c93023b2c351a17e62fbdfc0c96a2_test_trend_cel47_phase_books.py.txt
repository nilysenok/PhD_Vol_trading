"""Book composition, one lag/cost, completed clocks and original state memory."""
from copy import deepcopy
import numpy as np
import pytest
import oracle47 as O
from fixtures47 import TICKERS,bars,market,market17,repeated_session_fixture
from adapter47 import module
@pytest.fixture
def G():return module('cel_grid47')
@pytest.fixture
def S():return module('cel_sel47')

def controlled_market(S,monkeypatch,rotation=False):
 mk=market17(220);state={t:(np.ones(220,bool),np.ones(220)) for t in TICKERS}
 S22=module('cel_sel22');S37=module('cel_sel37');S38=module('cel_sel38');ALLOC=module('cel_sel25')
 monkeypatch.setattr(S22,'states22',lambda mk,p,cache=None:state)
 def wp(mk,p,cache=None):
  assert p.name==O.C02 and p.o('top')==3 and p.wp_win==504 and p.wp_level_pct==50
  assert not getattr(p,'q47_kind','') and not getattr(p,'q46_kind','')
  return {}
 monkeypatch.setattr(S37,'wp_series',wp);monkeypatch.setattr(S38,'wp_values',lambda *a:np.ones(17))
 def scores(mk,p,f,unit_level=None):
  score=np.arange(17,0,-1,dtype=float)
  if rotation:
   days=mk.cal['D'];month=np.datetime64(f,'D').astype('datetime64[M]');prior=days[(days.astype('datetime64[M]')==month)&(days<=np.datetime64(f,'D'))]
   if len(prior)>=6:score[:6]=[8,7,6,20,19,18]
  return score
 monkeypatch.setattr(S,'scores47',scores);monkeypatch.setattr(ALLOC,'scores25',scores)
 monkeypatch.setattr(ALLOC.SEL4,'abs_flags',lambda *a:None);monkeypatch.setattr(ALLOC.SEL4,'abs_pass',lambda *a:np.ones(17,bool))
 return mk,state


def test_same_calendars_unit_valid_identity_exact_C02(G,S,monkeypatch):
 mk,_=controlled_market(S,monkeypatch);event=S.calendar_events
 monkeypatch.setattr(S,'calendar_events',lambda days,k=1,e=1:event(days,1,1))
 ours=S.positions47(mk,G.make47('G47A',6,1),{})
 old=module('cel_sel25').positions25(mk,G.BASE,{})
 assert set(ours)==set(old)==set(TICKERS)
 for t in TICKERS:assert np.array_equal(ours[t],old[t])


def test_two_rosters_union6_each3_and_material_half_cash_before_second_event(G,S,monkeypatch):
 mk,_=controlled_market(S,monkeypatch,rotation=True)
 out=S.book_grid47(mk,G.make47('G47A',6,1),{})
 assert out['book_weights']==[.5,.5] and len(out['books'])==2
 first,second=map(np.asarray,out['books']);native=np.asarray(out['native'])
 assert first.shape==second.shape==native.shape
 assert np.array_equal(native,.5*first+.5*second)
 assert all((np.abs(b)>0).sum(axis=1).max()<=3 for b in (first,second))
 assert ((np.abs(native)>0).sum(axis=1)==6).any(), 'new maxn concealed union6'
 assert not second[:5].any(), 'A2 traded before first K6 event'
 assert (native.sum(axis=1)/17<=1+1e-12).all() and (native.max(axis=1)/17<=.5+1e-12).all()


def test_book_stats47_honest_union6_scale_and_no_legacy_R32(G,S,monkeypatch):
 mk,_=controlled_market(S,monkeypatch,rotation=True);RUN=module('cel_run47');R32=module('cel_run32')
 monkeypatch.setattr(R32,'point_stats32',lambda *a:(_ for _ in ()).throw(AssertionError('legacy maxn reached47')))
 info=RUN.book_stats47(mk,G.make47('G47A',6,1),{})
 assert info['book_count']==2 and info['maxn']==6 and info['maxn_by_book']==[3,3]
 assert info['nominal_legacy_scale']==17/3
 assert info['desired_weight_sum_max']<=1+1e-12 and info['actual_bar_weight_sum_max']<=1+1e-12


def test_final_money_one_cm_one_lag_one_net_fee_when_books_rotate():
 M=module('cel_metr');b=bars([100.,100.,100.,100.])
 a=np.array([.5,0,0,0.]);z=np.array([0,.5,.5,.5])
 total=.5*a+.5*z;native=17*total;want=O.money(b.c,b.o,native);got=M.bar_series(b,native)
 for k in ('pos','g_close','g_next','cost','entries'):assert np.allclose(got[k],want[k],rtol=0,atol=1e-12)
 assert got['cost'][2]==0 and got['cost'][1]>0
 independent_sum=.5*M.bar_series(b,17*a)['cost']+.5*M.bar_series(b,17*z)['cost']
 assert independent_sum[2]>got['cost'][2], 'fixture did not distinguish sum of book fees'
 assert O.SCALE==17/3 and O.SCALE!=17/6


def test_positions47_never_calls_final_money_before_combination(G,S,monkeypatch):
 mk,_=controlled_market(S,monkeypatch);M=module('cel_metr');calls=[]
 def forbidden(*a,**kw):calls.append(True);raise AssertionError('M before aggregate positions')
 monkeypatch.setattr(M,'bar_series',forbidden)
 out=S.positions47(mk,G.make47('G47A',6,1),{})
 assert set(out)==set(TICKERS) and calls==[]


def test_held_raw_vote_phase_does_not_reset_on_seat_or_month(S):
 raw,why=S.vote_phase(np.array([[1,1,0],[1,0,0],[0,1,0],[0,0,0]],np.int8),2)
 assert list(raw)==[1,1,1,0]


def test_pullback_unit_mask_does_not_reset_raw_timer_own_oracle():
 k,d,j=repeated_session_fixture();n=len(k);yes=[True]*n;allow=np.ones(n,bool);allow[1:4]=False
 out=O.pullback(k,d,j,yes,yes,yes,yes,yes,3,allow)
 assert list(out['raw'])==[1,1,1,1,1,1,1,0]
 assert not out['effective'][1:4].any() and out['raw'][1:4].all()


def test_pullback_prefix_survives_future_longer_sessions(S):
 k,d,j=repeated_session_fixture();yes=np.ones(len(k),bool)
 full,_=S.pullback_phase(d,k,yes,yes,np.asarray(j),yes,3)
 for end in (2,4,6,len(k)):
  short,_=S.pullback_phase(d[:end],k[:end],yes[:end],yes[:end],np.asarray(j[:end]),yes[:end],3)
  assert np.array_equal(short,full[:end])


def test_A_fullsource_not_restart_at_half_identity_own():
 days=np.arange('2017-01-02','2017-01-24',dtype='datetime64[D]')
 full=O.calendar_events(days,6,1)[1]
 restarted=O.calendar_events(days[8:],6,1)[1]
 assert not np.array_equal(restarted,full[8:]), 'fixture must catch half restart'

def test_entry_multiplier_snapshot_belongs_to_new_B_raw_phase_not_seat():
 S12=module('cel_sel12')
 raw=np.array([0,1,1,1,0,1,1,0],bool);flag=np.array([1,0,1,1,1,1,0,0],bool)
 m=S12.entry_mult(raw,flag,.5)
 assert np.allclose(m[1:4],.5) and np.allclose(m[5:7],1)


def test_composed_same_ticker_sum_one_money_lag_not_double_lag():
 M=module('cel_metr');b=bars([100.,110.,121.,121.],opening=[100.,105.,115.,121.])
 # Aggregate signal changes at index0; financial position starts once at index1.
 a=np.array([.5,.5,0,0]);z=np.array([.5,.5,0,0]);s=17*(.5*a+.5*z)
 got=M.bar_series(b,s);want=O.money(b.c,b.o,s)
 assert got['pos'][1]>0 and got['pos'][0]==0
 assert np.allclose(got['g_close'],want['g_close'],rtol=0,atol=1e-12)
 assert got['g_close'][1]>0, 'financial lag applied twice'

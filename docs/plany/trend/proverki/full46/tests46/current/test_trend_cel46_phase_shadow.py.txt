"""Original phase, completed-own clock, unit legs and unchanged C02 teacher."""
from copy import deepcopy
import numpy as np
import pandas as pd
import pytest
import oracle46 as O
from fixtures46 import bars,market,market17,close_from_returns
from adapter46 import module
@pytest.fixture
def G():return module('cel_grid46')
@pytest.fixture
def S():return module('cel_sel46')

def phase_market():
 db=bars(close_from_returns([-.01]*30+[.01]*60))
 hb=bars(np.full(43,100.),db.days[22:65]);return market({'AFLT':db},{'AFLT':hb}),db,hb

def test_rejected_B_original_episode_does_not_reenter_after_later_improvement(G,S):
 mk,db,hb=phase_market();base=np.ones(43,bool);base[25]=False;mult=np.ones(43);mult[:4]=0;mult[4:9]=.5
 value=O.downside(db.c,20);expected=O.phase(base,hb.day,db.days,value,.5)
 q,m,why=S.phase_result(mk,G.make46('G46B',20,50),'AFLT',base,mult)
 assert not expected[:25].any() and expected[26:].all()
 assert np.array_equal(q,expected) and np.array_equal(m,mult)

@pytest.mark.parametrize('fam,w,q,kind',[('G46A',20,15,'lag1_corr'),('G46A',60,0,'lag1_corr'),('G46B',20,35,'downside_square'),('G46B',60,50,'downside_square'),('G46C',20,25,'gap_body_disagreement'),('G46C',40,50,'gap_body_disagreement')])
def test_exact_threshold_included_with_base_zero_and_original_m_unchanged(G,S,monkeypatch,fam,w,q,kind):
 db=bars(np.ones(100)*100);hb=bars(np.ones(4)*100,db.days[-4:]);mk=market({'AFLT':db},{'AFLT':hb})
 monkeypatch.setattr(S,kind,lambda *a,**kw:np.full(len(db.c),q/100))
 base=np.array([0,1,1,0],bool);mult=np.array([1.,0.,.5,1.])
 out,m,why=S.phase_result(mk,G.make46(fam,w,q),'AFLT',base,mult)
 assert np.array_equal(out,base) and np.array_equal(m,mult)

@pytest.mark.parametrize('fam,w,q',[('G46A',20,0),('G46B',20,50),('G46C',20,50)])
def test_current_daily_bar_cannot_complete_missing_own_history(G,S,fam,w,q):
 db=bars(close_from_returns(np.linspace(.001,.002,w)));hb=bars([100.],db.days[-1:])
 out,_,why=S.phase_result(market({'AFLT':db},{'AFLT':hb}),G.make46(fam,w,q),'AFLT',np.ones(1,bool),np.ones(1))
 assert not out[0] and 'history' in str(why).lower()

@pytest.mark.parametrize('fam,w,q',[('G46A',20,0),('G46B',20,50),('G46C',20,50)])
def test_own_complete_sessions_not_global_calendar_length(G,S,fam,w,q):
 days=np.datetime64('2017-01-02')+np.arange(65).astype('timedelta64[D]')*3
 db=bars(close_from_returns(np.linspace(.001,.002,64)),days);hb=bars([100.],days[-1:]+np.timedelta64(1,'D'))
 out,_,_=S.phase_result(market({'AFLT':db},{'AFLT':hb}),G.make46(fam,w,q),'AFLT',np.ones(1,bool),np.ones(1))
 assert out[0]

def test_current_future_OHLC_mutation_preserves_previous_phase(G,S):
 mk,db,hb=phase_market();p=G.make46('G46B',20,50);base=np.ones(43,bool);base[25]=False
 q,_,_=S.phase_result(mk,p,'AFLT',base,np.ones(43));bad=deepcopy(mk);cut=hb.day[12]
 for tf,per in bad.bars.items():
  for b in per.values():
   for k in ('o','h','l','c'):getattr(b,k)[b.day>cut]*=1.5
 changed,_,_=S.phase_result(bad,p,'AFLT',base,np.ones(43))
 assert np.array_equal(q[hb.day<=cut],changed[hb.day<=cut])

def test_unit_cut_does_not_restart_original_phase(G,S):
 days=pd.bdate_range('2014-01-01','2015-05-04').values.astype('datetime64[D]')
 db=bars(np.ones(len(days))*100,days);hd=np.array(['2014-12-17','2014-12-18','2015-01-20','2015-01-21','2015-01-22','2015-05-04'],dtype='datetime64[D]')
 hb=bars(np.ones(6)*100,hd);base=np.array([0,1,1,1,0,1],bool)
 q,_,_=S.phase_result(market({'IRAO':db},{'IRAO':hb}),G.make46('G46B',20,50),'IRAO',base,np.ones(6))
 assert list(q)==[0,1,0,0,0,1]

def test_phase_unit_api_receives_exact_decision_day_for_both_C_legs(G,S,monkeypatch):
 U=module('cel_unit44');real=U.pair_ok;calls=[]
 def spy(t,left,right,decision,include_current=False):
  calls.append((np.asarray(left),np.asarray(right),np.asarray(decision),include_current))
  return real(t,left,right,decision,include_current)
 monkeypatch.setattr(U,'pair_ok',spy)
 db=bars(np.ones(70)*100);hb=bars([100.],db.days[-1:]+np.timedelta64(1,'D'));d=hb.day[0]
 q,_,_=S.phase_result(market({'AFLT':db},{'AFLT':hb}),G.make46('G46C',20,50),'AFLT',np.ones(1,bool),np.ones(1))
 assert q[0]
 relevant=[(a,b,c,x) for a,b,c,x in calls if np.asarray(c==d).all() and not x]
 assert any(np.any(a<b) for a,b,c,x in relevant), 'missing Cprev→O validity'
 assert any(np.asarray(a==b).all() for a,b,c,x in relevant), 'missing O→C validity'
 assert all(np.asarray(a<d).all() and np.asarray(b<d).all() for a,b,c,x in relevant)

def test_shadow_unchanged_C02_N3_p50_all_families(G,S,monkeypatch):
 calls=[];old=module('cel_sel37');marker={}
 def spy(mk,p,cache=None):
  assert p.name==O.C02 and p.o('top')==3 and p.wp_win==504 and p.wp_level_pct==50
  assert not getattr(p,'q46_kind','') and not getattr(p,'q45_kind','') and not getattr(p,'q44_kind','')
  calls.append(p);return marker
 monkeypatch.setattr(old,'wp_series',spy)
 for p in G.dv_points():assert S.shadow_descriptor(p).name==O.C02 and S.wp_series46(object(),p,{}) is marker
 assert len(calls)==12

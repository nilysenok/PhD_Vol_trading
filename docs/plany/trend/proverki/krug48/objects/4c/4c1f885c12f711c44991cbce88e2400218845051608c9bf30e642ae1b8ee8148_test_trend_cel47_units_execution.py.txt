"""Unit domains, needed UNKNOWN truth and physical combined money limits."""
import numpy as np
import pandas as pd
import pytest
import oracle47 as O
from fixtures47 import TICKERS,bars,market,repeated_session_fixture
from adapter47 import module
@pytest.fixture
def G():return module('cel_grid47')
@pytest.fixture
def S():return module('cel_sel47')

def known_unit_market(end='2015-01-21'):
 global_days=pd.bdate_range('2014-01-01',end).values.astype('datetime64[D]')
 pre=pd.bdate_range('2014-01-01','2014-12-18').values.astype('datetime64[D]');post=pd.bdate_range('2015-01-20',end).values.astype('datetime64[D]')
 own=np.r_[pre,post];price=np.r_[np.linspace(.005,.0071,len(pre)),np.linspace(.79,1.1,len(post))]
 daily={t:bars(price,own) if t=='IRAO' else bars(np.ones(len(global_days))*100,global_days) for t in TICKERS}
 return market(daily)

def old_base_states(mk):
 out={}
 for t,b in mk.bars['H4'].items():
  on=np.zeros(len(b.c),bool)
  if t=='IRAO':on[100:]=True
  out[t]=(on,np.ones(len(b.c)))
 return out

def test_invalid_LEVEL_excluded_before_percentile(S,G):
 mk=known_unit_market();score=S.scores47(mk,G.make47('G47A',6,1),np.datetime64('2015-01-22'))
 j=TICKERS.index('IRAO');assert np.isneginf(score[j]) and np.allclose(np.delete(score,j),.5,rtol=0,atol=1e-12)

def test_USED_scalar_only_AND_keeps_correct_LEVEL_rank(S,G,monkeypatch):
 mk=known_unit_market('2015-12-01');S22=module('cel_sel22')
 monkeypatch.setattr(S22,'states22',lambda mk,p,cache=None:old_base_states(mk))
 p=G.make47('G47A',6,1);f=np.datetime64('2015-12-01');j=TICKERS.index('IRAO')
 assert np.isfinite(S.scores47(mk,p,f)[j])
 dates,order,ok=S.review47(mk,p,{},k=1,e=1)
 i=int(np.flatnonzero(np.asarray(dates,dtype='datetime64[D]')==f)[0])
 assert not ok[i,j] and j in order[i]

def test_original_C02_WPA_min20_and_truncated504(S,G):
 S38=module('cel_sel38');days=pd.bdate_range('2017-01-01',periods=90).values.astype('datetime64[D]')
 first=np.zeros(90,bool);first[-20:]=True;up=np.ones(90,bool)
 series={t:(days,first.copy(),up.copy()) for t in TICKERS};p=G.make47('G47A',6,1);f=days[-1]+np.timedelta64(1,'D')
 assert np.all(S38.wp_values(series,f,p)==1)
 series[TICKERS[0]][1][-20]=False
 assert np.isnan(S38.wp_values(series,f,p)[0])

def test_unsafe_legacy_identity_is_NOT_gold_cash_crossing_refuses_before_M(S,G,monkeypatch):
 mk=known_unit_market();S22=module('cel_sel22');M=module('cel_metr');U=module('cel_unit44')
 monkeypatch.setattr(S22,'states22',lambda mk,p,cache=None:old_base_states(mk))
 calls=[]
 def forbidden(*a,**kw):calls.append(True);raise AssertionError('cash engine reached before refusal')
 monkeypatch.setattr(M,'bar_series',forbidden)
 with pytest.raises(U.UnitPricingError):S.positions47(mk,G.make47('G47A',6,1),{})
 assert calls==[], 'unknown safety may not be overridden to mirror unsafe legacy'

def test_unknown_vote_entry_does_not_invent_zero_exit(S):
 U=module('cel_unit44')
 raw,why=S.vote_phase(np.array([[1,-1,0],[1,1,-1],[0,1,-1]],np.int8),2)
 assert list(raw)==[0,1,1]
 with pytest.raises(U.UnitPricingError):S.vote_phase(np.array([[1,1,0],[0,0,-1]],np.int8),2)

def test_aggregate_cm_cap_is_guarded_before_money_no_renormalization(S,G,monkeypatch):
 from test_trend_cel47_phase_books import controlled_market
 mk,_=controlled_market(S,monkeypatch);M=module('cel_metr');calls=[]
 mk.bars['H4'][TICKERS[0]].cm=np.full(len(mk.bars['H4'][TICKERS[0]].c),4.)
 def forbidden(*a,**kw):calls.append(True);raise AssertionError('money before effective capital guard')
 monkeypatch.setattr(M,'bar_series',forbidden)
 with pytest.raises(ValueError):S.positions47(mk,G.make47('G47A',6,1),{})
 assert calls==[]

def test_one_aggregate_execution_cm_xc_dividend_fee_matches_own_oracle():
 M=module('cel_metr');b=bars([100.,100.,90.,91.,92.],opening=[100.,100.,85.,90.,91.])
 b.div=np.array([0.,0.,8.7,0.,0.]);b.cm=np.array([1.,.5,1.,1.,1.]);b.xc=np.array([0.,1.,0.,0.,0.])
 s=np.array([1.,1.,0.,1.,0.]);expected=O.money(b.c,b.o,s,b.div,b.cm,b.xc);got=M.bar_series(b,s)
 for key in ('pos','g_close','g_next','cost','entries'):assert np.allclose(got[key],expected[key],rtol=0,atol=1e-12)

def test_C_bad_pair_unknown_setup_discard_not_cash_gain(S):
 out,why=S.pullback_setup(np.array([4.,3.,2.,3.]),2,pair_valid=np.array([1,0,1],bool))
 assert not out[-1] and 'unit' in str(why).lower()


def test_numeric_flags_nan_never_become_known_votes(S):
 for bad in (np.nan,np.inf):
  with pytest.raises(ValueError):S.vote_phase(np.array([[1.,1.,bad]]),2)
 with pytest.raises(ValueError):S.pullback_phase(np.array(['2017-01-02'],dtype='datetime64[D]'),np.array([100]),np.array([np.nan]),np.array([True]),np.array([-1]),np.array([False]),1)

@pytest.mark.parametrize('which,field,bad',[(w,f,x) for w,f in [('close','P'),('close','G'),('next','G'),('close','C'),('close','Ct'),('close','E'),('close','M'),('next','P'),('next','C'),('next','E'),('next','M')] for x in [np.nan,np.inf]])
def test_runtime_required_financial_output_nonfinite_aborts_before_eval_save(tmp_path,monkeypatch,which,field,bad):
 from test_trend_cel47_storage import context,fake_financial_context,records
 RUN=module('cel_run47');G=module('cel_grid47')
 bundle,rate,ledger=context(RUN,tmp_path,'bad_required_output47')
 finished,wide=fake_financial_context(RUN,bundle,monkeypatch)
 names=[p.name for p in G.krug47()];calls=[];sunk=[];bad_evaluated=[]
 corrupt=[]
 def producer(bundle,p):
  calls.append(p.name);pair=[wide(),wide()]
  for w in pair:
   w.dates=np.array(['2017-01-02','2017-01-03'],dtype='datetime64[D]')
   w.Ct=w.C.copy();w.E=np.zeros((2,17))
  if p.name==names[2]:
   w=pair[which=='next'];arr=np.asarray(getattr(w,field),float).copy();arr[0,0]=bad;setattr(w,field,arr);corrupt.extend(pair)
  return tuple(pair)
 def eval_spy(wc,*a,**kw):
  if any(wc is w for w in corrupt):bad_evaluated.append(True)
  return {'sharpe':1.}
 def sink(p,wc,wn):
  if p.name==names[2]:raise AssertionError('required invalid financial output reached save')
  sunk.append(p.name)
 monkeypatch.setattr(RUN.R13,'wides13',producer);monkeypatch.setattr(RUN.R6,'eval6',eval_spy)
 with pytest.raises(ValueError):
  RUN.run_krug47(bundle,rate,__import__('pandas').DataFrame(),51.882352941176474,log=lambda *a:None,ledger=ledger,series_sink=sink)
 assert bad_evaluated==[] and sunk==names[:2] and calls==[G.CONTROL]+names[:3]
 rows=records(ledger.path)
 assert [r['point_name'] for r in rows if r['status']=='completed']==names[:2]
 assert [r['point_name'] for r in rows if r['status']=='started']==names[:3]
 assert not any(r['status']=='blocked_unit' for r in rows)

@pytest.mark.parametrize('bad',['scale_nan','scale_inf','scale_wrong','date_NaT','date_reverse','date_future','date_mismatch'])
def test_runtime_required_native_scale_and_dates_contract_before_eval(tmp_path,monkeypatch,bad):
 from test_trend_cel47_storage import context,fake_financial_context,records
 RUN=module('cel_run47');G=module('cel_grid47')
 bundle,rate,ledger=context(RUN,tmp_path,'bad_native_contract47')
 finished,wide=fake_financial_context(RUN,bundle,monkeypatch);calls=[];evaluated=[];saved=[]
 def producer(bundle,p):
  calls.append(p.name);wc,wn=wide(),wide()
  if p.name!=G.CONTROL:
   if bad.startswith('scale_'):wc.scale={'scale_nan':np.nan,'scale_inf':np.inf,'scale_wrong':17/6}[bad]
   elif bad=='date_NaT':wc.dates[0]=np.datetime64('NaT')
   elif bad=='date_reverse':wc.dates=wc.dates[::-1]
   elif bad=='date_future':wc.dates[-1]=np.datetime64('2022-01-01')
   else:wn.dates[-1]+=np.timedelta64(1,'D')
  return wc,wn
 def evaluate(*a,**kw):evaluated.append(True);raise AssertionError('invalid native contract reached eval')
 def sink(*a):saved.append(True);raise AssertionError('invalid native contract reached save')
 monkeypatch.setattr(RUN.R13,'wides13',producer);monkeypatch.setattr(RUN.R6,'eval6',evaluate)
 with pytest.raises(ValueError):RUN.run_krug47(bundle,rate,__import__('pandas').DataFrame(),51.882352941176474,log=lambda *a:None,ledger=ledger,series_sink=sink)
 assert evaluated==saved==[] and calls==[G.CONTROL,G.krug47()[0].name]
 assert [r['status'] for r in records(ledger.path)]==['started']

"""Independent units/execution tests; first math remains immutable."""
import numpy as np
import pytest
import oracle48 as O
from runtime_fixtures48 import bars,market17
from adapter48 import module,source_frozen

@pytest.mark.parametrize('which,field,bad',[(w,f,x) for w,f in [('close','P'),('close','G'),('next','G'),('close','C'),('close','Ct'),('close','E'),('close','M'),('next','P'),('next','C'),('next','E'),('next','M')] for x in [np.nan,np.inf]])
def test_runtime_required_financial_output_nonfinite_aborts_before_eval_save(tmp_path,monkeypatch,which,field,bad):
 from test_trend_cel48_storage import context,fake_financial_context,records
 RUN=module('cel_run48');G=module('cel_grid48')
 bundle,rate,ledger=context(RUN,tmp_path,'bad_required_output48')
 finished,wide=fake_financial_context(RUN,bundle,monkeypatch)
 names=[p.name for p in G.krug48()];calls=[];sunk=[];bad_evaluated=[]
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
  RUN.run_krug48(bundle,rate,__import__('pandas').DataFrame(),51.882352941176484,log=lambda *a:None,ledger=ledger,series_sink=sink)
 assert bad_evaluated==[] and sunk==names[:2] and calls==[G.CONTROL]+names[:3]
 rows=records(ledger.path)
 assert [r['point_name'] for r in rows if r['status']=='completed']==names[:2]
 assert [r['point_name'] for r in rows if r['status']=='started']==names[:3]
 assert not any(r['status']=='blocked_unit' for r in rows)

@pytest.mark.parametrize('bad',['scale_nan','scale_inf','scale_wrong','date_NaT','date_reverse','date_future','date_mismatch'])
def test_runtime_required_native_scale_and_dates_contract_before_eval(tmp_path,monkeypatch,bad):
 from test_trend_cel48_storage import context,fake_financial_context,records
 RUN=module('cel_run48');G=module('cel_grid48')
 bundle,rate,ledger=context(RUN,tmp_path,'bad_native_contract48')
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
 with pytest.raises(ValueError):RUN.run_krug48(bundle,rate,__import__('pandas').DataFrame(),51.882352941176484,log=lambda *a:None,ledger=ledger,series_sink=sink)
 assert evaluated==saved==[] and calls==[G.CONTROL,G.krug48()[0].name]
 assert [r['status'] for r in records(ledger.path)]==['started']


def known_unit_market(end='2015-12-01'):
 import pandas as pd
 from runtime_fixtures48 import TICKERS,market
 days=pd.bdate_range('2014-01-01',end).values.astype('datetime64[D]')
 pre=pd.bdate_range('2014-01-01','2014-12-18').values.astype('datetime64[D]');post=pd.bdate_range('2015-01-20',end).values.astype('datetime64[D]')
 own=np.r_[pre,post];price=np.r_[np.linspace(.005,.0071,len(pre)),np.linspace(.79,1.1,len(post))]
 daily={t:bars(price,own) if t=='IRAO' else bars(np.ones(len(days))*100,days) for t in TICKERS}
 return market(daily)


def test_original_monthly_LEVEL_and_USED_scalar_masks_remain_distinct(monkeypatch):
 from runtime_fixtures48 import TICKERS
 S=module('cel_sel48');G=module('cel_grid48');mk=known_unit_market('2015-01-21');j=TICKERS.index('IRAO')
 score=S.scores48(mk,G.make48('G48A',1,0),np.datetime64('2015-01-22'))
 assert np.isneginf(score[j]) and np.allclose(np.delete(score,j),.5,rtol=0,atol=1e-12)
 mk=known_unit_market();S22=module('cel_sel22')
 def states(mk,p,cache=None):
  out={}
  for t,b in mk.bars['H4'].items():
   raw=np.zeros(len(b.c),bool)
   if t=='IRAO':raw[100:]=True
   out[t]=(raw,np.ones(len(raw)))
  return out
 monkeypatch.setattr(S22,'states22',states)
 p=G.make48('G48A',1,0);f=np.datetime64('2015-12-01')
 assert np.isfinite(S.scores48(mk,p,f)[j])
 dates,order,ok=S.review48(mk,p,{})
 i=int(np.flatnonzero(np.asarray(dates,dtype='datetime64[D]')==f)[0])
 assert not ok[i,j] and j in order[i]


def test_teacher_WPA_original_min20_and504_window():
 import pandas as pd
 from runtime_fixtures48 import TICKERS
 S38=module('cel_sel38');G=module('cel_grid48');days=pd.bdate_range('2017-01-01',periods=90).values.astype('datetime64[D]')
 first=np.zeros(90,bool);first[-20:]=True;up=np.ones(90,bool);series={t:(days,first.copy(),up.copy()) for t in TICKERS}
 p=G.make48('G48A',1,0);f=days[-1]+np.timedelta64(1,'D');assert np.all(S38.wp_values(series,f,p)==1)
 series[TICKERS[0]][1][-20]=False;assert np.isnan(S38.wp_values(series,f,p)[0])


def test_actual_combined_cm_cap_fails_before_money_no_crop(monkeypatch):
 from test_trend_cel48_phase_books import controlled_market
 from runtime_fixtures48 import TICKERS
 S=module('cel_sel48');G=module('cel_grid48');mk,_=controlled_market(S,monkeypatch);M=module('cel_metr');called=[]
 mk.bars['H4'][TICKERS[0]].cm=np.full(len(mk.bars['H4'][TICKERS[0]].c),4.)
 def forbidden(*a,**kw):called.append(True);raise AssertionError('effective cap reached money')
 monkeypatch.setattr(M,'bar_series',forbidden)
 with pytest.raises(ValueError):S.positions48(mk,G.make48('G48B',10,3),{})
 assert called==[]


def test_cash_UNKNOWN_requires_actual_nonzero_used_leg_not_statuslabel():
 U=module('cel_unit44');day=np.array(['2014-12-17','2014-12-18','2015-01-20','2015-01-21'],dtype='datetime64[D]')
 b=bars([.006,.007,.79,.80],day);s=np.array([8.5,8.5,0,0])
 issues=U.cash_issues44(b,s,'IRAO');assert issues and all(np.isfinite(v['exposure']) and v['exposure']!=0 for v in issues)
 with pytest.raises(U.UnitPricingError):U.assert_cash44(b,s,'IRAO')
 assert U.cash_issues44(b,np.zeros(4),'IRAO')==[]

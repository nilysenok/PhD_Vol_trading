from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('checked384',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi384_386.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def data():
 rng=np.random.default_rng(42);X=rng.normal(size=(330,3));Y=np.roll(X,1,axis=0)@np.array([[2.,.4,-.8],[.9,-1.,.1],[.5,.7,1.]])+rng.normal(size=(330,3))*.1
 days=pd.date_range('2014-01-01',periods=len(X));return {'A':pd.DataFrame(X,index=days,columns=['D1','D2','D3'])},{'A':pd.DataFrame(Y,index=days,columns=['D1','D2','D3'])}


def direct(source,target,j,h):
 X=source.iloc[j-251-h:j+1-h].to_numpy();Y=target.iloc[j-251:j+1].to_numpy()
 H=np.eye(3);G=np.zeros((3,3))
 for x,y in zip(X,Y):H+=np.outer(x,x);G+=np.outer(x,y)
 return np.linalg.inv(H)@G


def test_direct_matrix_at_several_dates_lags_and_orientation():
 source,target=data();q=pd.DataFrame(dict(ticker=['A']*3,date=source['A'].index[[280,300,329]]+pd.Timedelta(days=1)))
 for h in (1,5,22):
  x,d=a.pair_features(q,h,source,target)
  for i,j in enumerate((280,300,329)):
   R=direct(source['A'],target['A'],j,h);expected=R.T@source['A'].iloc[j].to_numpy()
   np.testing.assert_allclose(x[i],expected,rtol=1e-12,atol=1e-14);assert d[i]==source['A'].index[j]


def test_direction_asymmetry_and_cross_channel_transfer():
 source,target=data();q=pd.DataFrame(dict(ticker=['A'],date=[source['A'].index[-1]+pd.Timedelta(days=1)]))
 forward,_=a.pair_features(q,1,source,target);reverse,_=a.pair_features(q,1,target,source)
 assert np.max(abs(forward-reverse))>.1
 R=direct(source['A'],target['A'],329,1);last=source['A'].iloc[-1].to_numpy();assert np.max(abs(forward[0]-np.diag(R)*last))>.01


def test_exact_252_pair_warmup_and_strict_query_date():
 source,target=data();h=5;days=source['A'].index
 q=pd.DataFrame(dict(ticker=['A']*3,date=[days[h+250]+pd.Timedelta(days=1),days[h+251]+pd.Timedelta(days=1),days[h+252]]))
 x,d=a.pair_features(q,h,source,target);np.testing.assert_array_equal(x[0],0.);assert np.any(x[1]!=0);np.testing.assert_array_equal(x[1],x[2]);assert d[2]==days[h+251]


def test_missing_history_stale_source_and_empty_series():
 source,target=data();days=source['A'].index;q=pd.DataFrame(dict(ticker=['A','A','B','A'],date=[days[0],days[-1]+pd.Timedelta(days=8),days[-1],days[-1]+pd.Timedelta(days=7)]))
 x,d=a.pair_features(q,1,source,target);np.testing.assert_array_equal(x[:3],0.);assert pd.isna(d[0]) and pd.isna(d[2]);assert d[1]==days[-1];assert np.any(x[3]!=0)


def test_future_values_and_future_calendar_removal():
 source,target=data();cut=source['A'].index[310];q=pd.DataFrame(dict(ticker=['A']*2,date=[cut-pd.Timedelta(days=1),cut]));x,d=a.pair_features(q,5,source,target)
 for remove in (False,True):
  ss={k:v.copy() for k,v in source.items()};tt={k:v.copy() for k,v in target.items()}
  if remove:ss['A']=ss['A'].loc[ss['A'].index<cut];tt['A']=tt['A'].loc[tt['A'].index<cut]
  else:ss['A'].loc[ss['A'].index>=cut]=100.;tt['A'].loc[tt['A'].index>=cut]=-100.
  y,e=a.pair_features(q,5,ss,tt);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e)


def test_source_and_target_must_have_exact_same_complete_lattice():
 source,target=data();q=pd.DataFrame(dict(ticker=['A'],date=[source['A'].index[-1]]));target['A']=target['A'].iloc[1:]
 with pytest.raises(AssertionError):a.pair_features(q,1,source,target)


def test_full17_calendar_and_per_paper_unit_invariance():
 rng=np.random.default_rng(7);days=pd.date_range('2014-01-01',periods=420);frames=[]
 for j in range(17):
  rv=np.exp(rng.normal(size=len(days))*.3);frames.append(pd.DataFrame(dict(ticker=str(j),date=days,rv=rv,jump=rv*rng.uniform(0.,1.,len(days)))))
 raw=pd.concat(frames,ignore_index=True);changed=raw.copy();changed.loc[changed.ticker.eq('0'),['rv','jump']]*=100.
 q=pd.DataFrame(dict(ticker=['0','1'],date=[days[-1]+pd.Timedelta(days=1)]*2));base={};scaled={}
 for n in (381,382,383):
  base[n],calendar=a.old.contrasts(raw,n);scaled[n],c2=a.old.contrasts(changed,n);pd.testing.assert_index_equal(calendar,c2)
 for n,(s,t) in a.FLOW.items():
  x,d=a.pair_features(q,5,base[s],base[t]);y,e=a.pair_features(q,5,scaled[s],scaled[t]);np.testing.assert_allclose(x,y,rtol=1e-12,atol=1e-14);np.testing.assert_array_equal(d,e)
 bad=raw.copy();bad.loc[bad.date.eq(days[10])&bad.ticker.eq('0'),'jump']=np.nan
 _,cal=a.old.contrasts(bad,381);assert days[10] not in cal and len(cal)==len(days)-1


def test_second_stage_mature_targets_strict_boundary():
 p=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)))
 X=np.column_stack([np.linspace(.1,.8,8),np.linspace(-.2,.3,8),np.ones(8)*.1]);cut=pd.Timestamp('2000-01-05');changed=p.copy();changed.loc[changed.tp.ge(cut),'rv']=1e10;mask=p.date.le(cut)
 for k in (5,22,63):
  first=a.old.slopes.regression(p,X,k);second=a.old.slopes.regression(changed,X,k)
  for x,y in zip(first,second):np.testing.assert_array_equal(x[mask],y[mask])

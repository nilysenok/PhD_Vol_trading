from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked417',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi417_419.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
U=[str(i) for i in range(17)]

def sample():
 rows=[]
 for date,shift in zip(pd.date_range('2019-01-02',periods=3),(0.,1.,2.)):
  for i,ticker in enumerate(U):rows.append(dict(ticker=ticker,tp=date,rv=(i+1.)+shift,H152_P22=1.))
 return pd.DataFrame(rows)

def test_equal_values_zero_means_and_ties():
 equal=np.full((2,17),3.)
 for n in (417,418,419):np.testing.assert_array_equal(a.innovations(equal,n),0.)
 z=np.array([np.arange(1,18.),np.r_[np.ones(8),2.,np.ones(8)*3]])
 for n in (417,418,419):np.testing.assert_allclose(a.innovations(z,n).mean(axis=1),0.,rtol=0,atol=1e-14)
 np.testing.assert_array_equal(a.innovations(z,419)[1],np.r_[np.full(8,-.5625),0.,np.full(8,.5625)])
 np.testing.assert_array_equal(a.innovations(np.linspace(.1,.9,17)[None,:],418),0.)

def test_common_factor_invariance_417_419():
 z=np.arange(1,35.).reshape(2,17)
 for n in (417,419):np.testing.assert_allclose(a.innovations(z,n),a.innovations(z*np.array([3.,7.])[:,None],n),rtol=1e-12,atol=1e-14)
 mixed=np.linspace(.2,2.,17)[None,:]
 assert not np.array_equal(a.innovations(mixed,418),a.innovations(mixed*3.,418))
 #When every z>=1, 418 algebraically equals 417 and is invariant as well.
 np.testing.assert_allclose(a.innovations(z,418),a.innovations(z,417),rtol=1e-12,atol=1e-14)

def test_zero_initial_ema_sequence_target_h_and_dispersion():
 p=sample();alpha=1/np.sqrt(6)
 for n in (417,418,419):
  states=a.state_matrix(p,5,n,U);vectors=a.innovations(p.pivot(index='tp',columns='ticker',values='rv').reindex(columns=U).to_numpy(),n);state=np.zeros(17);D=0.
  for j,vector in enumerate(vectors):
   state=(1-alpha)*state+alpha*vector;D=(1-alpha)*D+alpha*np.abs(vector).mean()
   np.testing.assert_array_equal(states.iloc[j,:17],state);assert states.D.iloc[j]==D
  np.testing.assert_allclose(states[U].mean(axis=1),0.,rtol=0,atol=1e-14)
  assert not np.array_equal(states,a.state_matrix(p,1,n,U))

def test_incomplete_date_skipped_for_everyone_and_first_dates():
 p=sample();missing=p.loc[~(p.tp.eq('2019-01-03')&p.ticker.eq('0'))]
 for n in (417,418,419):
  states=a.state_matrix(missing,5,n,U);assert states.index.tolist()==list(pd.to_datetime(['2019-01-02','2019-01-04']))
  q=pd.DataFrame(dict(ticker=['0']*3,date=pd.to_datetime(['2019-01-02','2019-01-04','2019-02-20']),tp=pd.to_datetime(['2020-01-01']*3)))
  x,d=a.query_features(q,states);np.testing.assert_array_equal(x[0],0.);assert pd.isna(d[0]) and d[1]==np.datetime64('2019-01-02') and d[2]==np.datetime64('2019-01-04');assert np.any(x[2]!=0)


def test_three_channels_and_future_row_presence_not_used():
 states=a.state_matrix(sample(),1,417,U);q=pd.DataFrame(dict(ticker=['0','8','16'],date=pd.to_datetime(['2019-01-04']*3),tp=pd.to_datetime(['2020-01-01']*3)));x,d=a.query_features(q,states);vector=states.loc['2019-01-03',U].to_numpy(float);D=states.loc['2019-01-03','D']
 for j,i in enumerate((0,8,16)):np.testing.assert_array_equal(x[j],[vector[i],abs(vector[i])-np.abs(vector).mean(),vector[i]*D])
 changed=q.assign(tp=pd.Timestamp('2050-01-01'));np.testing.assert_array_equal(x,a.query_features(changed,states)[0])
 p=sample();other=p.copy();other.loc[other.tp.ge('2019-01-04'),'rv']=1e10
 for n in (417,418,419):
  expected=a.query_features(q,a.state_matrix(p,1,n,U))[0]
  np.testing.assert_array_equal(expected,a.query_features(q,a.state_matrix(other,1,n,U))[0])
  future_absent=p.loc[~(p.tp.ge('2019-01-04')&p.ticker.eq('0'))]
  np.testing.assert_array_equal(expected,a.query_features(q,a.state_matrix(future_absent,1,n,U))[0])


def test_slopes_strict_maturity():
 p=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)));X=np.column_stack([np.linspace(.1,.8,8),np.linspace(-.2,.3,8),np.ones(8)*.1]);other=p.copy();cut=pd.Timestamp('2000-01-05');other.loc[other.tp.ge(cut),'rv']=1e10
 for k in (5,22,63):
  for x,y in zip(a.slopes.regression(p,X,k),a.slopes.regression(other,X,k)):np.testing.assert_array_equal(x[p.date.le(cut)],y[p.date.le(cut)])

from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('checked408',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi408_410.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def frame(days=('2014-01-01','2014-01-02'),names=None):
 names=names or [str(i) for i in range(13)];parts=[]
 for date in days:
  for ticker in names:parts.append(pd.DataFrame(dict(ticker=ticker,timestamp=pd.date_range(date+' 10:00',periods=51,freq='10min'),open=np.ones(51)*100,close=np.ones(51)*100)))
 return pd.concat(parts,ignore_index=True),names


def test_formulas_signs_and_zero_V_override():
 g=np.array([1.,-1.,0.]+[.2]*10);aa=np.array([2.,2.,0.]+[-.1]*10);b=np.array([3.,3.,0.]+[.1]*10);V=g*g+aa*aa+b*b
 got=a.ratios(g,aa,b,408);np.testing.assert_allclose(got[:2],[[1/14,4/14,4/14],[1/14,4/14,-4/14]])
 got=a.ratios(g,aa,b,409);np.testing.assert_allclose(got[:2],[[0.,6/14,12/14],[-6/14,0.,12/14]])
 for n in (408,409,410):np.testing.assert_array_equal(a.ratios(g,aa,b,n)[2],0.)
 assert np.median(np.delete(g,2))!=0. #410 must override even with nonzero market median.


def test_leave_one_out_median_not_mean_or_inclusive_and_units():
 g=np.arange(13,dtype=float);aa=np.ones(13);b=np.ones(13)*2;got=a.ratios(g,aa,b,410)
 for i in range(13):
  m=np.median([g[j] for j in range(13) if j!=i]);e=g[i]-m;den=m*m+e*e+5;np.testing.assert_allclose(got[i],[m*m/den,e*e/den,6*e/den])
 #Change own g while keeping comparison median fixed: reconstruct expected own contribution.
 x=g.copy();x[0]=100.;m=np.median(g[1:]);e=100-m;np.testing.assert_allclose(a.ratios(x,aa,b,410)[0],[m*m/(m*m+e*e+5),e*e/(m*m+e*e+5),6*e/(m*m+e*e+5)])


def test_adjacent_union_dates_do_not_bridge_missing_own_grid():
 p,names=frame(('2014-01-01','2014-01-02','2014-01-03'),[str(i) for i in range(14)]);p=p.loc[~(p.ticker.eq('0')&p.timestamp.eq(pd.Timestamp('2014-01-02 12:00')))]
 for n in (408,409,410):
  q=a.daily(p,n,names);assert len(q)==26 and '0' not in set(q.ticker)
 #A date with a single bar still breaks adjacency for all other names.
 p,names=frame(('2014-01-01','2014-01-03'));one=p.iloc[:1].copy();one.timestamp=pd.Timestamp('2014-01-02 10:00');p=pd.concat([p,one],ignore_index=True)
 assert a.daily(p,408,names).empty


def test_pause_coverage_and_first_day_no_transition():
 p,names=frame(('2014-01-01','2014-01-08'));q=a.daily(p,408,names);assert len(q)==13 and q.date.eq('2014-01-08').all()
 p,names=frame(('2014-01-01','2014-01-09'));assert a.daily(p,408,names).empty
 p,names=frame(names=[str(i) for i in range(12)]);assert a.daily(p,408,names).empty


def test_corporate_transition_excluded_before_ratio_guard_vtbr_unchanged():
 names=['IRAO','VTBR']+[str(i) for i in range(12)];p,_=frame(('2015-01-19','2015-01-20','2015-01-21'),names);p.loc[p.ticker.eq('IRAO')&p.timestamp.ge('2015-01-20'),['open','close']]*=100.
 q=a.daily(p,408,names);assert not ((q.ticker=='IRAO')&q.date.eq('2015-01-20')).any();assert ((q.ticker=='IRAO')&q.date.eq('2015-01-21')).any();assert q.ticker.eq('VTBR').sum()==2
 p.loc[p.ticker.eq('VTBR')&p.timestamp.ge('2015-01-20'),['open','close']]*=100.
 with pytest.raises(AssertionError):a.daily(p,408,names)


def test_guard_is_one_tenth_inclusive_and_before_coverage():
 for ratio in (.1,10.):
  p,names=frame();p.loc[p.timestamp.ge('2014-01-02'),['open','close']]*=ratio;assert len(a.daily(p,408,names))==13
 for ratio in (.099,10.01):
  p,names=frame(names=[str(i) for i in range(12)]);p.loc[p.timestamp.ge('2014-01-02'),['open','close']]*=ratio
  with pytest.raises(AssertionError):a.daily(p,408,names)


def test_open_close_indices_and_future_raw_mutation():
 p,names=frame(('2014-01-01','2014-01-02','2014-01-03'));day=p.timestamp.dt.normalize().eq('2014-01-02');p.loc[day,'open']=100*np.exp(.1);p.loc[day,'close']=100*np.exp(.3);p.loc[p.timestamp.eq('2014-01-02 18:20'),'close']=100*np.exp(.6)
 q=a.daily(p,408,names);expected=a.ratios(np.ones(13)*.1,np.ones(13)*.2,np.ones(13)*.3,408);np.testing.assert_allclose(q.loc[q.date.eq('2014-01-02'),['x1','x2','x3']],expected,rtol=1e-12,atol=1e-14)
 changed=p.copy()
 for j,ticker in enumerate(names):
  rows=changed.timestamp.ge('2014-01-03')&changed.ticker.eq(ticker);op=100*(1+.01*j);c5=op*np.exp(.1+.005*j);c50=c5*np.exp(-.05+.002*j)
  changed.loc[rows,'open']=op;changed.loc[rows,'close']=c5;changed.loc[rows&changed.timestamp.dt.time.eq(pd.Timestamp('18:20').time()),'close']=c50
 for n in (408,409,410):
  q1=a.daily(p,n,names);q2=a.daily(changed,n,names);pd.testing.assert_frame_equal(q1.loc[q1.date.lt('2014-01-03')].reset_index(drop=True),q2.loc[q2.date.lt('2014-01-03')].reset_index(drop=True),check_exact=True);assert np.any(q1.loc[q1.date.eq('2014-01-03'),['x1','x2','x3']].to_numpy()!=q2.loc[q2.date.eq('2014-01-03'),['x1','x2','x3']].to_numpy()),n


def test_centering_h_staleness_and_second_stage_maturity():
 days=pd.date_range('2014-01-01',periods=70);data=pd.DataFrame(dict(ticker=['A']*70,date=days,x1=np.arange(70.),x2=np.arange(70.)*2,x3=-np.arange(70.)));h=a.old.centered(data);assert h.date.iloc[0]==days[63];q=pd.DataFrame(dict(ticker=['A']*3,date=[days[63],days[65],days[-1]+pd.Timedelta(days=8)]));x,d=a.old.old.features(q,h,2);np.testing.assert_array_equal(x[[0,2]],0.);assert np.any(x[1]!=0) and pd.isna(d[0]) and d[2]==days[-1]
 p=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)));X=np.random.default_rng(42).normal(size=(8,3));mut=p.copy();cut=pd.Timestamp('2000-01-05');mut.loc[mut.tp.ge(cut),'rv']=1e10;mask=p.date.le(cut)
 for k in (5,22,63):
  for x,y in zip(a.old.slopes.regression(p,X,k),a.old.slopes.regression(mut,X,k)):np.testing.assert_array_equal(x[mask],y[mask])

from pathlib import Path
import importlib.util
import pandas as pd
import numpy as np
import pytest
s=importlib.util.spec_from_file_location('audit381',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi381_383.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def raw():
 days=pd.bdate_range('2014-01-01',periods=440);rows=[]
 for i,d in enumerate(days):
  for j in range(17):
   rv=np.exp(.1*np.sin(i/9+j)+i/500+j/50)
   rows.append(dict(ticker=str(j),date=d,rv=rv,jump=rv*(.2+.1*np.sin(i/7+j))))
 return pd.DataFrame(rows),days


def test_calendar_prior22_full_means_and_exact_reconstruction():
 p,days=raw();data,calendar=a.contrasts(p,381)
 assert len(calendar)==440 and data['0'].index[0]==days[85]
 g=data['0'];np.testing.assert_allclose(g.slow+g.D1+g.D2+g.D3,g.y,rtol=1e-14,atol=1e-14)
 #One missing paper removes the entire date, before V or contrasts are built.
 p=p.loc[~(p.date.eq(days[100])&p.ticker.eq('16'))]
 _,calendar=a.contrasts(p,381);assert days[100] not in calendar


def test_direct_252_pairs_boundary_and_source_dates_stale_or_before_start():
 p,_=raw();data,_=a.contrasts(p,382);g=data['0'];h=5;j=h+251
 q=pd.DataFrame({'ticker':['0']*4,'date':[g.index[0],g.index[j],g.index[j]+pd.Timedelta(days=1),g.index[-1]+pd.Timedelta(days=8)]})
 x,source=a.pair_features(q,h,data)
 np.testing.assert_array_equal(x[[0,1,3]],np.zeros((3,3)));assert pd.isna(source[0]) and source[1]==g.index[j-1] and source[-1]==g.index[-1]
 v=g[['D1','D2','D3']].to_numpy();old=v[j-251-h:j+1-h];new=v[j-251:j+1]
 expected=np.sum(old*new,axis=0)/(1+np.sum(old*old,axis=0))*v[j]
 np.testing.assert_array_equal(x[2],expected)


def test_units_and_future_input_mutation():
 p,days=raw();scaled=p.copy();scaled.loc[scaled.ticker.eq('0'),['rv','jump']]*=100.
 q=pd.DataFrame({'ticker':['0'],'date':[days[410]]})
 changed=p.copy();changed.loc[changed.date.ge(q.date.iloc[0]),['rv','jump']]*=1000
 for n in (381,382,383):
  d,_=a.contrasts(p,n);ss,_=a.contrasts(scaled,n);future,_=a.contrasts(changed,n)
  x,_=a.pair_features(q,5,d);xx,_=a.pair_features(q,5,ss);xxx,_=a.pair_features(q,5,future)
  assert np.any(x!=0);np.testing.assert_allclose(x,xx,rtol=1e-12,atol=1e-14);np.testing.assert_array_equal(x,xxx)


def test_gate_and_strict_slope_targets():
 a.APPROVED=False
 with pytest.raises(AssertionError,match='admission'):a.history('full',381)
 p=pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2020-01-01','2020-01-04','2020-01-06']),
 'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-08']),'rv':[3.,4.,5.],'F':[1.]*3})
 x=np.array([[1.,0.,0.],[1.,1.,0.],[0.,1.,1.]])
 changed=p.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']*=1e6
 xx=x.copy();xx[2:]*=30
 for k in (5,22,63):
  B,beta=a.slopes.regression(p,x,k);other,bb=a.slopes.regression(changed,xx,k)
  assert B[1]!=0;np.testing.assert_array_equal(B[:2],other[:2]);np.testing.assert_array_equal(beta[:2],bb[:2])


def test_zero_jump_is_valid_calendar_and_zero_signal_not_missing():
 p,days=raw();p['jump']=0.
 data,calendar=a.contrasts(p,382)
 assert len(calendar)==len(days) and len(data['0'])==len(days)-85
 query=pd.DataFrame({'ticker':['0'],'date':[days[411]]})
 x,source=a.pair_features(query,22,data)
 np.testing.assert_array_equal(x,np.zeros((1,3)));assert source[0]==days[410]

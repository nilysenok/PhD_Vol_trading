"""Independent K596 rational and optimisation synthetic gate, no historical input."""
import unittest
from fractions import Fraction as Q
import numpy as np
from scipy.optimize import minimize
import core593 as a

def literal(p,L):
 p=[Q.from_float(float(v)) for v in p];L=Q.from_float(float(L));m=len(p)-1;prod=p[0]*p[-1];q=[prod/v for v in p[::-1]]
 def calc(path,K):
  sig=[(v>K)-(v<K) for v in path];I=[j for j in range(1,m+1) if sig[j]*sig[j-1]<0];d=[abs(v-K)/(v+K) for v in path]
  return (Q(-sig[0]*sum(sig[1:-1]),m-1),sum((2*min(d[j-1],d[j])/(d[j-1]+d[j]) for j in I),Q(0))/m,Q(sum(2*j-m-1 for j in I),(m-1)*max(1,len(I)))),Q(len(I),m)
 out=[]
 for K in (L,p[0]*p[0]/L):
  hp,np_=calc(p,K);hq,nq=calc(q,K);out.append(dict(A=tuple((x+y)/2 for x,y in zip(hp,hq)),C=tuple((x-y)/2 for x,y in zip(hp,hq)),Np=np_,Nq=nq,Hp=hp,Hq=hq))
 return out
class Cases(unittest.TestCase):
 def test_literal_random(self):
  rng=np.random.default_rng(596)
  for n in (3,5,20):
   for _ in range(15):
    p=np.exp(rng.normal(0,.1,n));L=float(np.exp(rng.normal(0,.1)));self.assertEqual(a.geometry(p,L),literal(p,L))
 def test_constant(self):
  for level in (.9,1.,1.1):
   result=a.geometry([1.,1.,1.],level)
   for r in result:self.assertEqual(r['C'],(0,0,0));self.assertEqual(r['Np'],0)
 def test_equal_ends(self):self.assertEqual(a.geometry([1.,1.2,.9,1.],1.),literal([1.,1.2,.9,1.],1.))
 def test_touch_is_not_strict(self):
  result=a.geometry([.9,1.,1.1],1.)[0];self.assertEqual(result['Np'],0);self.assertEqual(result['Hp'][1],0)
 def test_cross_without_touch(self):self.assertEqual(a.geometry([.9,1.1,.9],1.)[0]['Np'],1)
 def test_adjacent_float(self):
  lo=np.nextafter(1.,0.);hi=np.nextafter(1.,2.);self.assertEqual(a.geometry([lo,hi,lo],1.),literal([lo,hi,lo],1.))
 def test_reciprocal_double(self):
  p=[Q(9,8),Q(3,4),Q(5,4),Q(7,8)];K=p[0]*p[-1];q=[K/v for v in p[::-1]];self.assertEqual([K/v for v in q[::-1]],p)
 def test_time_H3(self):
  p=[9,12,11,8,7];x=a.measure_level(p,10)[0];y=a.measure_level(p[::-1],10)[0];self.assertEqual(x[2],-y[2])
 def test_scale_power_two(self):
  p=np.array([.9,1.1,1.05,.8]);self.assertEqual(a.geometry(p,1.),a.geometry(p*8,8.))
 def test_bounds(self):
  for row in a.geometry([.9,1.1,.8,1.2,1.05,.7],1.):
   self.assertTrue(0<=row['Hp'][1]<=row['Np']);self.assertTrue(all(abs(v)<=1 for v in row['Hp']))
 def test_run_tie_first(self):
  t=np.array(['2016-01-01T10:00','2016-01-01T10:10','2016-01-01T11:00','2016-01-01T11:10'],dtype='datetime64[m]');self.assertEqual(a.longest(t),(0,2))
 def test_run_break(self):
  t=np.array(['2016-01-01T10:00','2016-01-01T11:00','2016-01-01T11:10','2016-01-01T11:20'],dtype='datetime64[m]');self.assertEqual(a.longest(t),(1,4))
 def test_dimensions(self):
  raw,_=a.path_features([1.,1.2,.8],.9);R,T=a.design(raw[None,:],np.array([.05]),np.array([.04]),np.array([.1]));self.assertEqual(R.shape,(1,23));self.assertEqual(T.shape,(1,25))
 def test_convexity_and_gradient(self):
  rng=np.random.default_rng(1);X=rng.normal(size=(80,4));z=np.exp(rng.normal(size=80));b=rng.normal(size=4)*.1;g,H,_,_=a.derivatives(b,X,z);self.assertGreaterEqual(np.linalg.eigvalsh(H).min(),22-1e-12)
  fun=lambda b:np.sum(z*np.exp(-X@b)+X@b)/17+11*np.dot(b,b)
  eps=1e-5;fd=np.array([(fun(b+np.eye(4)[j]*eps)-fun(b-np.eye(4)[j]*eps))/(2*eps) for j in range(4)]);np.testing.assert_allclose(g,fd,rtol=1e-8,atol=1e-9)
 def test_independent_minimum(self):
  rng=np.random.default_rng(6);X=rng.normal(size=(100,7));z=np.exp(rng.normal(size=100));b,n,_,_=a.solve(X,z);self.assertLess(n,1e-9)
  f=lambda v:np.sum(z*np.exp(-X@v)+X@v)/17+11*v@v
  ref=minimize(f,np.zeros(7),jac=lambda v:a.derivatives(v,X,z)[0],hess=lambda v:a.derivatives(v,X,z)[1],method='trust-exact',options={'gtol':1e-10});self.assertLessEqual(f(b),ref.fun+1e-12)
 def test_empty_fit(self):
  b,n,_,_=a.solve(np.empty((0,23)),np.zeros(0));np.testing.assert_array_equal(b,0);self.assertEqual(n,0)
 def test_zero_labels(self):
  X=np.ones((20,1));b,n,_,_=a.solve(X,np.zeros(20));self.assertAlmostEqual(b[0],-20/(17*22),places=13);self.assertLess(n,1e-9)
 def test_constant_signal_zero(self):
  b,n,_,_=a.solve(np.zeros((10,1)),np.ones(10)*100);np.testing.assert_array_equal(b,0)
if __name__=='__main__':unittest.main()

import pandas as pd
import inputs593 as inp

def fake_history():
 days=pd.date_range('2014-06-01',periods=60);out={}
 for ticker in inp.TICKERS:
  frame=pd.DataFrame(dict(ticker=ticker,date=days,rv=.01,jump=.001))
  stamps=[d+pd.Timedelta(hours=10,minutes=10*i) for d in days for i in range(4)]
  bars=pd.DataFrame(dict(timestamp=stamps,close=np.tile([1.,1.02,.99,1.01],len(days))))
  out[ticker]=inp.states(frame,bars,ticker)
 return out

def test_guard_before_open():
 from unittest.mock import patch
 import pytest
 with patch.object(inp.ds,'dataset',side_effect=AssertionError('opened')):
  with pytest.raises(AssertionError):inp.read_prefix(inp.PRICE,[],'date','2019-12-31')

def test_hypothetical_calendar_and_target_horizon():
 history=fake_history();s=pd.Timestamp('2014-07-05');a=inp.query(history,[s],1,True);assert np.isfinite(a['Y']).all();assert (a['tp']==np.datetime64('2014-07-06')).all();assert (a['source_date']==np.datetime64('2014-07-04')).all()
 h22=inp.query(history,[s],22,True);assert (h22['tp']==np.datetime64('2014-07-27')).all()

def test_future_mutation_and_cut():
 history=fake_history();s=pd.Timestamp('2014-07-05');before=inp.query(history,[s],5,False)
 changed={}
 for ticker,state in history.items():
  copy={k:(v.copy() if hasattr(v,'copy') else v) for k,v in state.items()};future=state['dates']>=s
  for col in ['B','fallback','A','rv','raw']:copy[col][future]=1000
  changed[ticker]=copy
 after=inp.query(changed,[s],5,False)
 for col in before:
  if col!='days':np.testing.assert_array_equal(before[col],after[col])
 cut={}
 for ticker,state in history.items():
  valid=state['dates']<s;d={}
  for col,v in state.items():
   if col=='dates':d[col]=v[valid]
   elif isinstance(v,np.ndarray):d[col]=v[valid]
   else:d[col]=v
  cut[ticker]=d
 after=inp.query(cut,[s],5,False)
 for col in before:
  if col!='days':np.testing.assert_array_equal(before[col],after[col])

def test_no_session_today_does_not_remove_prediction():
 history=fake_history();s=pd.Timestamp('2014-07-05');one=inp.query(history,[s],1,False)
 # Removing the future/current session from source axes leaves all query inputs unchanged.
 ticker=inp.TICKERS[0];state=history[ticker];ix=state['dates']<s
 for col,v in list(state.items()):
  if col=='dates' or isinstance(v,np.ndarray):state[col]=v[ix]
 two=inp.query(history,[s],1,False)
 for col in ('B','active','supported','R','T','C'):np.testing.assert_array_equal(one[col],two[col])

def test_invalid_window_not_compressed():
 history=fake_history();state=history[inp.TICKERS[0]];frame=state['frame'].copy();frame.loc[25,'rv']=0
 days=state['dates'];bars=pd.DataFrame(dict(timestamp=[d+pd.Timedelta(hours=10,minutes=10*i) for d in days for i in range(4)],close=np.tile([1.,1.02,.99,1.01],len(days))))
 updated=inp.states(frame,bars,inp.TICKERS[0]);assert not np.isfinite(updated['B'][30]);assert updated['fallback'][30]>0

def test_IRAO_break_stays_in_window():
 dates=pd.date_range('2014-12-20',periods=60);frame=pd.DataFrame(dict(ticker='IRAO',date=dates,rv=.01,jump=.001));bars=pd.DataFrame(dict(timestamp=[d+pd.Timedelta(hours=10,minutes=10*i) for d in dates for i in range(4)],close=np.tile([1.,1.02,.99,1.01],len(dates))))
 s=inp.states(frame,bars,'IRAO');ix=dates.get_loc(inp.BAD);assert not np.isfinite(s['B'][ix+10]);assert not s['supported'][ix] and not s['supported'][ix+1];assert s['fallback'][ix]>0

def test_states_rebuilt_after_future_change_and_physical_cut():
 days=pd.date_range('2014-06-01',periods=60);frame=pd.DataFrame(dict(ticker='AFLT',date=days,rv=.01,jump=.001));bars=pd.DataFrame(dict(timestamp=[d+pd.Timedelta(hours=10,minutes=10*i) for d in days for i in range(4)],close=np.tile([1.,1.02,.99,1.01],len(days))))
 first=inp.states(frame,bars,'AFLT');cut=pd.Timestamp('2014-07-05');f=frame.copy();b=bars.copy();f.loc[f.date.ge(cut),'rv']=100.;b.loc[b.timestamp.ge(cut),'close']=200.
 changed=inp.states(f,b,'AFLT');short=inp.states(frame[frame.date.lt(cut)],bars[bars.timestamp.lt(cut)],'AFLT');n=len(short['dates'])
 for col in ['B','fallback','A','t','raw','supported']:
  np.testing.assert_array_equal(first[col][:n],changed[col][:n]);np.testing.assert_array_equal(first[col][:n],short[col])

def test_parent_frozen_residual_step_and_no_target_input():
 # The two-stage scalar fit conditions on the fitted parent and does not refit it.
 rng=np.random.default_rng(59);X=rng.normal(size=(80,3));z=np.exp(rng.normal(size=80));parent,n,_,_=a.solve(X,z);saved=parent.copy();F=np.exp(X@parent);contrast=rng.normal(size=(80,1));child,n,_,_=a.solve(contrast,z/F);np.testing.assert_array_equal(parent,saved);assert n<=1e-9

def test_loss_increment_zero_continuation():
 for y in (0.,.2,2.):
  f=.17;step=.4;delta=(y/f)*np.expm1(-step)+step
  if y>0:np.testing.assert_allclose(delta,a.metric(y,f*np.exp(step))-a.metric(y,f),rtol=1e-12,atol=1e-14)
  else:assert delta==step

def test_training_future_cut_and_replacement_all_parameters():
 import run593 as experiment
 dates=pd.date_range('2014-08-01',periods=140);cut=pd.Timestamp('2014-11-01');hist={};changed={};short={}
 for ticker in inp.TICKERS:
  frame=pd.DataFrame(dict(ticker=ticker,date=dates,rv=.01*(1+.1*np.sin(np.arange(len(dates))/7)),jump=0.))
  bars=pd.DataFrame(dict(timestamp=[d+pd.Timedelta(hours=10,minutes=10*i) for d in dates for i in range(4)],close=np.tile([1.,1.02,.99,1.01],len(dates))))
  hist[ticker]=inp.states(frame,bars,ticker)
  other=frame.copy();other.loc[other.date.ge(cut),'rv']*=1000;futurebars=bars.copy();futurebars.loc[futurebars.timestamp.ge(cut),'close']*=200
  changed[ticker]=inp.states(other,futurebars,ticker);short[ticker]=inp.states(frame[frame.date.lt(cut)],bars[bars.timestamp.lt(cut)],ticker)
 days=dates[dates>=pd.Timestamp('2014-10-01')]
 a=experiment.train(hist,days,cut,5,'synthetic593a');b=experiment.train(changed,days,cut,5,'synthetic593b');c=experiment.train(short,days,cut,5,'synthetic593c')
 for rule in a:np.testing.assert_array_equal(a[rule],b[rule]);np.testing.assert_array_equal(a[rule],c[rule])

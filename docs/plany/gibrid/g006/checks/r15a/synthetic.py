"""Synthetic-only R15A gate. No source path, parquet or historical IO."""
import unittest,math
from fractions import Fraction as Q
import numpy as np
import kernel as a
class Tests(unittest.TestCase):
 def sample(self,n=24):
  X=[[Q(i%5),Q(i*i%13),Q(7)] for i in range(n)];Y=[Q(1+(i*i%17),100) for i in range(n)];E=[[Q(i%3+1),Q(i%4+2),Q(i%5+3)] for i in range(n)]
  return X,Y,E
 def test_pair_identity(self):
  for y,m,e in [(Q(0),Q(3),[1,2,5]),(Q(7),Q(2),[2,3,7]),(Q(1),Q(1),[1,1,1])]:
   error=sum(((y-m)*(1/Q(e[k])-1/Q(e[j])))**2 for j,k in ((0,1),(0,2),(1,2)))
   self.assertEqual(error,a.components(e)[2]*(y-m)**2)
 def test_factors_and_units(self):
  for e in ([1,2,3],[2,2,3],[1,1,1]):
   l,r,k=a.components(e);L,R,K=a.components([Q(x)*7 for x in e]);self.assertEqual(L,l/49);self.assertEqual(R,r);self.assertEqual(K,k/49)
  self.assertNotEqual(a.components([1,2,3])[1],a.components([1,2,7])[1])
 def test_weights(self):
  _,_,E=self.sample();w,reason=a.weights(E)
  self.assertTrue(all(sum(v)==len(E) for v in w.values()));self.assertFalse(any(reason.values()))
  self.assertNotEqual(w['A'],w['H']);self.assertTrue(a.same_weights([1,2,0],[3,6,0]));self.assertFalse(a.same_weights([1,2,0],[3,0,6]))
 def test_equal_and_zero_kappa(self):
  E=[[Q(1)]*3,[Q(2)]*3,[Q(3)]*3];w,r=a.weights(E)
  self.assertEqual(set(k for k,v in r.items() if v),{'R','A','H'})
  for name in ('R','A','H'):self.assertEqual(w[name],w['W'])
  self.assertNotEqual(w['L'],w['W'])
 def test_single_positive_mass(self):
  X,Y,_=self.sample();E=[[Q(1)]*3]*23+[[Q(1),Q(2),Q(3)]];w,_=a.weights(E);s=a.system(X,Y,w['A']);fit=a.solve(s)
  self.assertEqual(s['ybar'],Y[-1]);self.assertTrue(all(x==0 for x in s['b']));self.assertTrue(all(t==0 for t in fit['theta']))
  self.assertTrue(all(v>0 for j,v in enumerate(s['variance']) if j in s['keep']))
 def test_stacked(self):
  X,Y,E=self.sample();w,_=a.weights(E);s=a.system(X,Y,w['A']);A,b=a.stacked_system(X,Y,E)
  self.assertEqual(A,s['A']);self.assertEqual(b,s['b'])
  self.assertIsNone(a.stacked_system(X,Y,[[1,1,1]]*len(X)))
 def test_gradient_and_intercept(self):
  X,Y,E=self.sample();w,_=a.weights(E)
  for weights in w.values():
   s=a.system(X,Y,weights);fit=a.solve(s);t=a.exact_solution(s['A'],s['b']);self.assertEqual(sum((wi*(y-s['ybar']-sum(((r[j]-s['xbar'][j])*v for j,v in zip(s['keep'],t)),Q())) for wi,r,y in zip(weights,X,Y)),Q()),0)
   self.assertLess(fit['radius'],Q(1,10**40))
 def records(self,n=30):
  d=np.datetime_as_string(np.arange(np.datetime64('2014-06-09'),np.datetime64('2014-12-01')));y=[Q(i*i%41+1,1000) for i in range(len(d))];records=[a.at(d,y,'AFLT',d[i]) for i in range(70,70+n)];return records,[Q(i%5+1,100) for i in range(n)]
 def test_21_22_and_missing(self):
  r,y=self.records();cold=a.fit(r[:21],y[:21]);self.assertTrue(all(v==22 for v in a.predict(cold,r[0])['codes'].values()))
  warm=a.fit(r[:22],y[:22]);self.assertEqual(warm['n'],22)
  q=dict(r[0],ok=False);self.assertFalse(any(a.predict(warm,q)['active'].values()))
  q=dict(r[0],g=0);self.assertFalse(any(a.predict(warm,q)['active'].values()))
 def test_equal_weights_same_model(self):
  r,y=self.records();e=[Q(1),Q(2),Q(3)]
  for rec in r:rec['E']=e
  fit=a.fit(r,y);self.assertTrue(all(fit['models'][k] is fit['models']['W'] for k in a.MODELS))
  p=a.predict(fit,r[0]);self.assertTrue(all(p['mu'][k]==p['mu']['W'] for k in a.MODELS));self.assertFalse(any(p['different'].values()))
 def test_all_prices_equal_nonzero_g_after_rounding(self):
  d=np.datetime_as_string(np.arange(np.datetime64('2014-06-09'),np.datetime64('2014-10-01')));y=[Q(1)]*len(d);y[69]=Q(math.nextafter(1.,math.inf));r=a.at(d,y,'AFLT',d[70]);self.assertEqual(r['g'],1);self.assertEqual(r['E'],[Q(1)]*3)
 def test_mean_midpoint(self):
  lo=1.;hi=math.nextafter(1.,math.inf);mid=(Q(lo)+Q(hi))/2
  s=dict(keep=[],ybar=mid,xbar=[],theta=[],radius=Q());self.assertEqual(a.mean_rounded(s,[]),Q(lo))
  s['ybar']=mid+Q(1,2**100);self.assertEqual(a.mean_rounded(s,[]),Q(hi));s['ybar']=mid-Q(1,2**100);self.assertEqual(a.mean_rounded(s,[]),Q(lo))
 def test_rank_double(self):
  self.assertEqual(a.transition_rank([1,2,3],1,3),2);self.assertEqual(a.transition_rank([1,1,3],1,3),1);self.assertEqual(a.transition_rank([1,1,1],1,1),0)
 def test_zero_columns(self):
  X=[[Q(1),Q(2)]]*22;Y=[Q(i) for i in range(22)];s=a.system(X,Y,[Q(1)]*22);self.assertEqual(s['keep'],[]);self.assertEqual(a.mean_rounded(a.solve(s),X[0]),sum(Y)/22)
 def test_dependent(self):
  X=[[Q(i),Q(2*i)] for i in range(22)];Y=[Q(i*i) for i in range(22)];s=a.system(X,Y,[Q(1)]*22);t=a.exact_solution(s['A'],s['b']);self.assertEqual(len(t),2)
 def test_future_prefix(self):
  d=np.datetime_as_string(np.arange(np.datetime64('2014-06-09'),np.datetime64('2015-03-01')))[::2];Y=[Q(i*i%47+1,1000) for i in range(len(d))];cut=d[120]
  r=[a.at(d,Y,'AFLT',s) for s in d];ix=[i for i,v in enumerate(r) if v['ok'] and i+22<len(d) and d[i+22]<cut];self.assertNotIn(98,ix)
  model=a.fit([r[i] for i in ix],[Y[i+22] for i in ix]);later=Y[:120]+[Q(999)]*(len(Y)-120);r2=[a.at(d,later,'AFLT',s) for s in d];other=a.fit([r2[i] for i in ix],[later[i+22] for i in ix])
  self.assertEqual(model['weights'],other['weights']);query=a.at(d[:120],Y[:120],'AFLT',cut);self.assertEqual(a.predict(model,query),a.predict(other,query))
 def test_risk_bound(self):
  for e in [(Q(1),Q(3)),(Q(2),Q(1))]:
   F,G=e;d=1/G-1/F;tau=Q(str(math.log(float(F/G))))/d
   for mean in (tau-Q(1),tau+Q(1)):
    for estimate in (tau-Q(2),tau+Q(2)):
     if (mean-tau)*(estimate-tau)<0:self.assertLessEqual(abs(d)*abs(mean-tau),abs(d)*abs(mean-estimate))
if __name__=='__main__':unittest.main(verbosity=2)

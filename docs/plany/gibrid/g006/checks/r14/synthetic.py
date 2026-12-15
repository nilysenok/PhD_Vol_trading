"""Synthetic-only gate: no historical IO, preserves all first failures."""
import unittest, numpy as np, math
from fractions import Fraction as Q
from kernel import *
class Synthetic(unittest.TestCase):
 def axis(self,n=100):
  d=np.datetime_as_string(np.arange(np.datetime64('2014-01-01'),np.datetime64('2014-01-01')+n));y=[Q((i*i%47)+1,1000) for i in range(n)];return d,y
 def test_future_and_prefix(self):
  d,y=self.axis();s=d[80];r=at(d,y,'AFLT',s)
  y2=y[:80]+[Q(1000)]*20
  self.assertEqual(r,at(d,y2,'AFLT',s));self.assertEqual(r,at(d[:80],y[:80],'AFLT',s))
 def test_no_current_value(self):
  d,y=self.axis();r=at(d,y,'AFLT',d[70]);y[70]=Q(999);self.assertEqual(r,at(d,y,'AFLT',d[70]))
 def test_cold_zero_and_g(self):
  d,y=self.axis();self.assertFalse(at(d,y,'AFLT',d[62])['ok']);self.assertTrue(all(at(d,[Q()]*100,'AFLT',d[80])['E']))
  r=at(d,[Q(1)]*100,'AFLT',d[80]);self.assertEqual(r['g'],0);self.assertFalse(r['ok'])
 def test_break_and_no_compression(self):
  d=np.datetime_as_string(np.arange(np.datetime64('2015-01-01'),np.datetime64('2015-05-01')));y=[Q(1)]*len(d)
  self.assertIn('break',at(d,y,'IRAO','2015-01-21')['backs'][0]);self.assertEqual(at(d,y,'AFLT','2015-01-21')['backs'][0],'')
  self.assertNotIn('break',at(d,y,'IRAO','2015-04-25')['backs'][2])
 def test_rank_pairs_ties(self):
  self.assertEqual(U([Q(1)]*5,[Q(1)]*17),0)
  r=[Q(i+1) for i in range(63)];s=state(r);a=r[:5];b=r[5:22]
  self.assertEqual(U(a,b),-1);self.assertEqual(s['z'][0],1)
  self.assertEqual(state(list(reversed(a))+list(reversed(b))+r[22:])['z'][0],s['z'][0])
 def test_deletion_extrema(self):
  for seed in range(10):
   r=[Q((i*i+seed*3)%29) for i in range(63)];s=state(r);a,b,g=s['a'],s['b'],s['g']
   exv=[g*((5*a-x)/4-b) for x in (min(r[:5]),max(r[:5]))]+[g*(a-(17*b-x)/16) for x in (min(r[5:22]),max(r[5:22]))]
   self.assertEqual(s['z'][1],int(min(exv)<=0));self.assertEqual(s['t'][1],int(max(exv)>=2*abs(a-b)))
 def test_exact_boundary_and_lags(self):
  r=[Q(2)]*5+[Q(1)]*17+[Q(3)]*41;s=state(r);self.assertEqual(s['z'][1],0)
  r[13]=Q(100);s2=state(r);self.assertEqual(s['z'][2],s2['z'][2])
 def test_rounding(self):
  a=1.;b=math.nextafter(a,math.inf);m=(Q(a)+Q(b))/2
  self.assertEqual(float(m),a);self.assertEqual(float(m+Q(1,2**100)),b)
  self.assertEqual(log_round(Q(1)),0.);self.assertEqual(tau_round(Q(a),Q(a)),a)
  t=tau_round(Q(a),Q(b));self.assertTrue(a<=t<=b)
 def test_log_cancellation(self):
  self.assertEqual((ex.atom(0,Q(2))+ex.atom(0,Q(3))-ex.atom(0,Q(6))).sign(),0)
  self.assertEqual(ex.atom(Q(1),Q(1)).sign(),1)
 def training(self):
  d,y=self.axis(130);rs=[at(d,y,'AFLT',d[k]) for k in range(65,105)];rs=[r for r in rs if r['ok']];ys=[Q(i%5+1,1000) for i in range(len(rs))];return rs,ys
 def test_ridge_forms_and_certificate(self):
  rs,ys=self.training();m=fit(rs,ys);self.assertGreaterEqual(m['n'],22)
  for key,c in m['models'].items():
   u=c['use'];self.assertGreaterEqual(c['radius'],0)
   for i in range(len(u)):
    self.assertLessEqual(abs(c['b'][i]-sum(c['A'][i][j]*c['theta'][j] for j in range(len(u)))),c['residual'])
  self.assertEqual(predict(m,rs[0]),predict(m,rs[0]))
 def test_constant_additions(self):
  rs,ys=self.training()
  for r in rs:r['z']=[1,0,1];r['t']=[0,1,1]
  m=fit(rs,ys);p=predict(m,rs[-1])
  for key in MODELS:self.assertEqual(p['mu'][key],p['mu']['W'])
 def test_21_and_empty_sign(self):
  rs,ys=self.training();m=fit(rs[:21],ys[:21]);p=predict(m,rs[0]);self.assertFalse(p['active']);self.assertTrue(all(v==22 for v in p['codes'].values()))
  rows=[r for r in rs if r['g']==rs[0]['g']]*3;model=fit(rows,[Q(1)]*len(rows));q=dict(rows[0],g=-rows[0]['g']);self.assertFalse(predict(model,q)['active'])
 def test_exact_gram_dependent(self):
  rows=[[Q(i),Q(2*i),Q(0)] for i in range(1,25)];avg,g=exact_gram(rows)
  self.assertEqual(g[0][1],2*g[0][0]);self.assertEqual(g[2][2],0)
 def test_blocks_intersection(self):
  sets=[{1,2,3},{2,3,4},{1,3,4}];self.assertTrue(all(len(s)==3 for s in sets));self.assertEqual(set.intersection(*sets),{3})
 def test_full_parent_distinguishing_examples(self):
  import random
  rng=random.Random(137);found=set()
  def fingerprint(r):
   A,B=r[:5],r[5:22];N,D=r[5:13],r[14:22]
   return (sum(A),sum(B),sum(r[22:]),min(A),max(A),min(B),max(B),sorted(A)[2],sorted(B)[8],sum(N),sum(D),sgn(-2*r[4]-r[3]+r[1]+2*r[0]),sum(r[j]>r[j+11] for j in range(11))>=6)
  for attempt in range(3000):
   r=[rng.randrange(1,21) for _ in range(63)];base=fingerprint(r);ss=state(list(map(Q,r)))
   if not ss['g']:continue
   for group in (list(range(5,13)),list(range(14,22))):
    i,j=rng.sample(group,2);delta=rng.choice((-3,-2,-1,1,2,3));v=r.copy();v[i]+=delta;v[j]-=delta
    if fingerprint(v)!=base:continue
    vv=state(list(map(Q,v)))
    for k in (0,2):
     if ss['z'][k]!=vv['z'][k]:found.add(k)
   if len(found)==2:break
  self.assertEqual(found,{0,2})
  # At fixed full parent, deletion flag is fixed by extrema and means.
  self.assertEqual(ss['z'][1],int(min([ss['g']*((5*ss['a']-x)/4-ss['b']) for x in (min(ss['A']),max(ss['A']))]+[ss['g']*(ss['a']-(17*ss['b']-x)/16) for x in (min(ss['B']),max(ss['B']))])<=0))
if __name__=='__main__':unittest.main(verbosity=2)

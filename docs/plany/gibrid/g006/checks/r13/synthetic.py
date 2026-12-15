"""Independent R13 synthetic proof before real inputs."""
import unittest,hashlib
from copy import deepcopy
from fractions import Fraction as Q
import pandas as pd
from model import *
from exact import atom,join

class Test(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.dates=list(pd.bdate_range('2014-06-02',periods=310))
  cls.raw=pd.DataFrame([(i,d,(k+1)/2**20) for i in NAMES for k,d in enumerate(cls.dates)],columns=['ticker','date','rv'])
  cls.axes,cls.rec=build(cls.raw)
 def test_exact_choice(self):
  self.assertEqual(choose(Q(0),(Q(1),Q(2),Q(3))),5)
  self.assertEqual(choose(Q(7),(Q(2),Q(2),Q(2))),5)
  self.assertEqual(choose(Q(3),(Q(1),Q(3),Q(9))),22)
 def test_windows(self):
  r=self.rec['AFLT'];self.assertEqual(r[0]['backs'],(2,2,2))
  self.assertEqual(r[5]['backs'],(0,1,1));self.assertEqual(r[22]['backs'],(0,0,1));self.assertEqual(r[63]['backs'],(0,0,0))
  self.assertEqual(r[100]['X'],1);self.assertEqual(r[100]['Xp'],0)
 def test_zero_and_bad(self):
  z=self.raw.copy();z.rv=0.;a,r=build(z);self.assertEqual(r['AFLT'][-1]['backs'],(2,2,2))
  idx=self.dates.index(BAD);r=self.rec['IRAO'];self.assertEqual(r[idx+1]['backs'],(1,1,1));self.assertIsNone(r[idx+1]['X'])
  self.assertEqual(r[idx+6]['backs'][0],0)
  train=attach(self.axes,self.rec)['IRAO'];bundle,rows=fit(train,BAD+pd.Timedelta(days=200))
  self.assertTrue(all(x['tp']!=BAD for x in rows))
 def test_query_without_presence_and_future(self):
  t=self.dates[230]
  short={i:([d for d in ds if d<t],y[:sum(d<t for d in ds)]) for i,(ds,y) in self.axes.items()}
  for i in ('AFLT','IRAO','SBER'):
   direct=at(short,i,t);self.assertEqual(direct,self.rec[i][230]);self.assertEqual(direct,at(self.axes,i,t))
  newer=deepcopy(self.axes)
  for i,(ds,y) in newer.items():
   newer[i]=(ds,[v if d<t else Q(100000) for d,v in zip(ds,y)])
  self.assertEqual(at(newer,'AFLT',t),at(self.axes,'AFLT',t))
 def test_donors(self):
  t=self.dates[230];d=self.dates[229]
  for removed,available in [(4,True),(5,False)]:
   axes=deepcopy(self.axes)
   for name in NAMES[1:removed+1]:
    ds,ys=axes[name];axes[name]=([v for v in ds if v!=d],[y for v,y in zip(ds,ys) if v!=d])
   r=at(axes,'AFLT',t);self.assertEqual(len(r['donors']),16-removed);self.assertEqual(r['M'] is not None,available)
 def test_oldquarter(self):
  t=pd.Timestamp('2014-07-01');r=at(self.axes,'AFLT',t);self.assertIsNone(r['old'])
  t=pd.Timestamp('2014-07-02');r=at(self.axes,'AFLT',t);self.assertEqual(r['old'],pd.Timestamp('2014-06-30'))
 def test_fixed_prices_permutation(self):
  t=self.dates[230];axes=deepcopy(self.axes);ds,y=axes['AFLT'];p=y[225:230];y[225:230]=p[::-1]
  a,b=at(self.axes,'AFLT',t),at(axes,'AFLT',t);self.assertEqual(a['E'],b['E']);self.assertEqual(a['X'],-b['X'])
 def test_cold_and_cut(self):
  rs=attach(self.axes,self.rec)['AFLT'];cut=self.dates[230];bundle,train=fit(rs,cut)
  self.assertTrue(all(r['tp']<cut for r in train));self.assertFalse(any(r['tp']==cut for r in train))
  cold,_=fit(rs,pd.Timestamp('2014-07-01'));o=predict(cold,self.rec['AFLT'][230]);self.assertTrue(all(o['codes'][s]==22 for s in RULES[3:]))
 def test_constant_market_no_repeat(self):
  r=[dict(X=1,Xp=0,M=1,Mp=1,Y=Q(k+1),tp=self.dates[k],ok=True,ticker='AFLT',E=(Q(1),Q(2),Q(3))) for k in range(30)]
  m=aggregate(r);self.assertEqual(conditional(m,1,1),marginal(m,1));self.assertEqual(conditional(m,1,-1),marginal(m,1))
  for v in r:v['Y']=Q(0)
  m=aggregate(r);self.assertEqual(conditional(m,1,1),Q(0))
 def test_stability_and_mask(self):
  row=dict(self.rec['AFLT'][230],E=(Q(1),Q(2),Q(4)),X=1,Xp=0,M=1,Mp=0,ok=True)
  rs=[]
  for q in range(2):
   for z in (-1,1):
    for k in range(30):rs.append(dict(row,Y=Q(1 if z==-1 else 4),M=z,tp=pd.Timestamp(f'2014-{3+q*3:02d}-10')))
  bundle,train=fit(rs,pd.Timestamp('2015-01-01'));info=core(bundle,row)
  self.assertTrue(info['supported']);self.assertTrue(info['candidate']);self.assertTrue(info['stable'])
  o=predict(dict(bundle,N=0,k=0),row);self.assertEqual(o['codes']['C'],o['codes']['A']);self.assertEqual(o['codes']['TC'],o['codes']['A'])
  for N,k in [(10,0),(10,10),(10,4)]:
   o=predict(dict(bundle,N=N,k=k),row);H=int.from_bytes(hashlib.sha256(f"R13|AFLT|{row['date']:%Y-%m-%d}".encode()).digest(),'big')
   self.assertEqual(o['mask'],N*H<k*2**256)
  one,_=fit(rs[:60],pd.Timestamp('2015-01-01'));self.assertFalse(core(one,row)['supported'])
  unstable=deepcopy(bundle);unstable['deleted']['2014Q1']=aggregate([dict(r,Y=Q(1)) for r in rs]);self.assertFalse(core(unstable,row)['stable'])
 def test_constant_target_and_permutation(self):
  ys=[Q(2)]*3;fs=[Q(1),Q(2),Q(3)];gs=[Q(5)]*3
  a=[1/g-1/f for f,g in zip(fs,gs)];mean=sum(a)/3
  j=sum(y*x for y,x in zip(ys,a))/3-sum(ys)/3*mean;self.assertEqual(j,0)
  self.assertGreater(join(atom(y*x,g/f) for y,x,g,f in zip(ys,a,gs,fs)).sign(),0)
  ys=[Q(1),Q(2),Q(8)];p=join(atom(sum(ys)/3*x,g/f) for x,g,f in zip(a,gs,fs))
  j=sum(y*x for y,x in zip(ys,a))-sum(ys)*mean
  d=join(atom(y*x,g/f) for y,x,g,f in zip(ys,a,gs,fs));self.assertEqual((d-p-atom(j)).sign(),0)

if __name__=='__main__':unittest.main(verbosity=2)

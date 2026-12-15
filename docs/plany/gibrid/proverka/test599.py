import unittest
from test597 import Revision,Check,Options
from core599 import *
def fake(n=26):
 s=np.arange(n)
 return [(s.copy(),s+5,np.random.default_rng(i).uniform(-.6,.6,(n,16)),1.5+np.sin(i+s)) for i in range(17)]
class Link(unittest.TestCase):
 def test_bothdates(self):
  data=fake()
  data[0][1][0]+=1
  data[0][0][2]+=1
  batch,weights,stats,rows=graph(data)
  self.assertEqual(rows[0]['n'],24)
  self.assertEqual(rows[-1]['n'],26)
  for a in weights.values():
   np.testing.assert_array_equal(a,a.T);self.assertAlmostEqual(a.sum(),17);self.assertEqual(a.trace(),0)
 def test_simple(self):
  data=fake()
  for i,(_,_,x,r) in enumerate(data):
   x[:,9]=0.;x[:,3]=-.5;x[:,11]=.1;r[:]=2.
  batch,weights,stats,rows=graph(data)
  self.assertEqual(rows[0]['nJ'],0);self.assertEqual(rows[0]['mN'],26)
  self.assertTrue((stats['mA']==26).all() and (stats['mD']==0).all())
  for key,val in weights.items():
   np.testing.assert_allclose(val,weights['G']);np.testing.assert_array_equal(estimate(batch,weights,key)[0],0.)
  for a in data:a[2][:,9]=.5
  batch,weights,*_=graph(data)
  for key in weights:np.testing.assert_allclose(estimate(batch,weights,key)[0],estimate(batch,weights,'G')[0])
 def test_transfer(self):
  data=fake()
  data[2][2][1:,9]=0.
  batch,weights,*_=graph(data)
  for key in 'AJ':
   self.assertEqual(weights[key][1,0],weights[key+'0'][0,16])
  i,norm=estimate(batch,weights,'I')
  self.assertEqual(i[3],0)
  self.assertEqual(assignment(i,batch[4])[3],0.)
  self.assertEqual(assignment(i,batch[4])[17],i[1])
  self.assertEqual(assignment(i,batch[4])[0],i[0])
 def test_weight(self):
  data=fake()
  data[0]=tuple(x[5:] for x in data[0])
  batch,weights,*_=graph(data)
  np.testing.assert_allclose(np.bincount(np.concatenate([t[0] for t in data]),batch[2]),1.)
  self.assertFalse(batch[4][0])
  for n in (0,21,22):
   batch,weights,*_=graph(fake(n))
   self.assertEqual(bool(np.linalg.norm(estimate(batch,weights,'AJ')[0])>0),n>=22)
 def test_penalty(self):
  data=fake()
  data[4][2][:,9]=0
  b,g,*_=graph(data)
  for rule in 'O P I G AJ'.split():
   use,func=functions(b,g,rule)
   self.assertFalse(use[5])
   t=np.linspace(-.8,.2,use.sum())
   value,grad,H=func(t)
   for e,d in zip(np.eye(len(t)),grad):
    self.assertAlmostEqual((func(t+1e-5*e)[0]-func(t-1e-5*e)[0])/2e-5,d,7)
    np.testing.assert_allclose((func(t+1e-5*e)[1]-func(t-1e-5*e)[1])/2e-5,H@e,atol=1e-8)
   self.assertGreater(np.linalg.eigvalsh(H).min(),1.)
   theta,_=estimate(b,g,rule)
   self.assertLess(np.linalg.norm(func(theta[use])[1]),1e-9)
 def test_return(self):
  b,g,*_=graph(fake())
  X=np.full((2,17,16),np.nan);f=np.ones((2,17))
  np.testing.assert_array_equal(prediction(X,f,f,[estimate(b,g,'A')[0]]),1)
if __name__=='__main__':unittest.main()

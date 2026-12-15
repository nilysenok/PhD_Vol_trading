from core609 import *
from test608 import Check,Revision,Options,Strip
import unittest
from types import SimpleNamespace
class Trust(unittest.TestCase):
 def setUp(self):
  self.v=np.arange('2014-12-10','2015-01-01',dtype='datetime64[D]')
  self.c=self.v[-1]+1
  self.mem={v:{i:(v-i-1,float((i+1)**2+j+1)) for i in range(17)} for j,v in enumerate(self.v)}
 def test_support(self):
  self.assertIsNotNone(profile(self.mem,self.c)[1])
  with self.assertRaises(AssertionError):profile(self.mem,self.c-1)
  del self.mem[self.v[3]][2]
  d,x,z=profile(self.mem,self.c);self.assertEqual(len(d),21);self.assertIsNone(x)
 def test_profile(self):
  for v in self.v:
   for i in range(17):self.mem[v][i]=(v-i-1,2. if i<16 else int(v.astype(int))**2)
  _,x,_=profile(self.mem,self.c)
  self.assertTrue((x[:,1]==0).all())
  for j,v in enumerate(self.v):
   for i in range(17):self.mem[v][i]=(v-i-1,j+1.)
  _,x,z=profile(self.mem,self.c)
  self.assertTrue((z==0).all())
  np.testing.assert_allclose(x[:,1],1.)
 def test_permutation(self):
  _,x,z=profile(self.mem,self.c)
  rev={v:{16-i:a for i,a in row.items()} for v,row in self.mem.items()}
  _,a,b=profile(rev,self.c)
  np.testing.assert_allclose(a,x[::-1],atol=1e-14)
  np.testing.assert_allclose(b,z[::-1],atol=1e-14)
 def test_stream(self):
  data=np.arange(34,dtype='<f8').tobytes()
  rows=[SimpleNamespace(days=2,sha256=hashlib.sha256(data).hexdigest())]
  self.assertEqual(len(data),decode(data,rows))
  for bad in (b'',data[:-1],data+b'1',data[::-1]):
   with self.assertRaises(AssertionError):decode(bad,rows)
 def test_time_weights(self):
  for n in (21,22):
   s=np.repeat(self.v[:n],np.arange(n)+1)
   X=np.ones((len(s),9));y=np.ones(len(s))*3.
   b=train([(s-1,s,X,y)],self.c,{},[])['NF'][0]
   if n<22:self.assertEqual(b,0.)
   else:self.assertAlmostEqual(b+1-3*np.exp(-b),0.)
 def test_blocks(self):
  d=np.arange('2014-06-01','2015-05-01',dtype='datetime64[D]')
  axes=[(d,np.exp(np.sin(np.arange(len(d))*(i+1)))) for i in range(17)]
  pan={d0:np.arange(1.,52.)*(1+int(d0.astype(int))%3) for d0 in d}
  memory={};prior=[]
  axes[1][1][d.searchsorted(self.c)-2]=0
  for a,b in [('2014-10-01','2015-01-01'),('2015-01-01','2015-04-01'),('2015-04-01','2015-05-01')]:
   cut=np.datetime64(a);end=np.datetime64(b)
   days=d[(d>=cut)&(d<end)]
   arr=[(ds[ds<end],y[ds<end]) for ds,y in axes]
   pack=signals(arr,cut,days,pan)
   _,raw,z=profile(memory,cut)
   X=design(pack,z);beta=train(prior,cut,{},[])
   F=forecast(X,pack[2][:,:,0],pack[3],beta)
   if len(prior)==0:self.assertTrue((F[:,:,1,None]==F[:,:,2:]).all())
   else:
    self.assertTrue((F[:,:,1,None]!=F[:,:,2:]).any())
    self.assertEqual(regressors(X,'NC')[5,16,1],z[0,0])
    self.assertEqual(regressors(X,'NR')[5,0,1],z[0,0])
   if end<=np.datetime64('2015-04-01'):
    obs,r=insert(memory,prior,arr,days,pack,X,1,raw is not None)
    if end==self.c:
     self.assertNotIn(1,obs[self.c-2]);self.assertTrue(any(row[-1]==0 for row in r))
if __name__=='__main__':unittest.main()

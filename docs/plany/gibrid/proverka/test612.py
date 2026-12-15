from core612 import *
from test610 import Ordered
import unittest
class Position(unittest.TestCase):
 def setUp(self):
  self.d=np.arange('2014-06-01','2015-05-01',dtype='datetime64[D]')
  self.c=np.datetime64('2014-10-01')
  self.ax=[(self.d,np.exp(-7+.35*np.sin((i+1)*np.arange(len(self.d))/6))) for i in range(17)]
 def test_gate(self):
  for n in (4,12):
   ok=3*n//4
   gate([True]*ok+[False]*(n-ok))
   with self.assertRaises(ValueError):gate([True]*(ok-1)+[False]*(n-ok+1))
 def test_features(self):
  Y=np.array([np.arange(1.,18.),np.ones(17)])
  a,b,h=values(Y)
  np.testing.assert_array_equal(b[0],np.arange(17)/16);self.assertTrue((b[1]==.5).all())
  Y[:,0]=999.
  np.testing.assert_array_equal(values(Y)[2][:,0],h[:,0])
  q=np.arange(44*17,dtype=float).reshape((44,17))+1
  for x,y in zip(values(q),values(q*np.arange(1,45)[:,None])):np.testing.assert_allclose(x,y,atol=1.e-14)
  a,b,h=values(np.ones_like(q));a[27,4]=-1;a[39,4]=1
  late,d,K,D=channels(a,b,h)
  self.assertLess(K[4,1],0)
  self.assertAlmostEqual(21*(late[4]-np.delete(a[22:,4],5).mean()),-1)
 def test_eligible(self):
  d=self.d[:50];axes=[(d,y[:50]) for ds,y in self.ax]
  pack=signals(axes,d[43],d[43:])
  X,w=features(axes,d[43:],pack)
  self.assertEqual(list(X[:,0,0,0]),[0.,1.,1.,1.,1.,1.,1.])
  axes[1][1][5]=0;axes[2][1][6]=np.nan
  x,_=features(axes,d[43:],pack)
  self.assertEqual(list(x[:,0,0,0]),[0.,0.,0.,1.,1.,1.,1.])
 def test_windows(self):
  d=self.d;dt=d[d>=self.c]
  pack=signals(self.ax,self.c,dt)
  X,w=features(self.ax,dt,pack)
  for j in (0,-1):
   s=dt[j]
   for ar in [[(d[d<s],y[d<s]) for d,y in self.ax],[(d,np.where(d>=s,999.,y)) for d,y in self.ax]]:
    xp=signals(ar,self.c,dt[[j]])
    x,_=features(ar,dt[[j]],xp)
    np.testing.assert_array_equal(X[j],x[0])
   sample=np.column_stack([y[d<s][-44:] for d,y in self.ax])
   odd=np.r_[np.arange(0,44,2),np.arange(1,44,2)]
   kp=channels(*values(sample[odd]))[2]
   np.testing.assert_allclose(X[j,:,:,0][:,[6,9,12]],kp,atol=1.e-14)
  rev=features(self.ax[::-1],dt,signals(self.ax[::-1],self.c,dt))[0]
  np.testing.assert_allclose(X[:,::-1],rev,atol=1.e-12)
 def test_all(self):
  c=self.c;d=self.d
  for j,h in enumerate(H):
   rows=[]
   for start,end in [('2014-10-01','2015-01-01'),('2015-01-01','2015-04-01')]:
    cut=np.datetime64(start);dt=d[(d>=cut)&(d<np.datetime64(end))]
    pack=signals(self.ax,cut,dt)
    x=features(self.ax,dt,pack)[0][:,:,:,j];xp=pack[1][:,:,j]
    f=forecast(x,xp,pack[2],train(rows,cut,{},[]))
    for k,r in enumerate(RULES[2:],2):
     if r[-1]!='G':self.assertLess(abs(np.log(f[:,:,k]/xp).sum(1)).max(),1.e-10)
    r=archive(self.ax,dt,h,x,xp)
    self.assertEqual(support(self.ax,dt,h),(len(dt)-h,len(r),len(r)))
    rows.extend(r)
if __name__=='__main__':unittest.main()

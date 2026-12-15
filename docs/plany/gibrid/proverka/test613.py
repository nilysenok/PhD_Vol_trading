from core613 import *
from test610 import Ordered
from test612 import Position
import unittest
class Reprice(unittest.TestCase):
 def setUp(self):
  self.d=np.arange('2014-06-01','2015-05-01',dtype='datetime64[D]')
  self.c=np.datetime64('2014-10-01')
  self.ax=[(self.d,np.exp(-7+.35*np.sin((i+1)*np.arange(len(self.d))/6))) for i in range(17)]
 def test_shapes(self):
  x=np.array([[0,1,-1,2],[0,1,-1,-4],[0,-3,3,1],[0,0,0,0],[0,0,0,0]],float)
  k=channels(x)
  np.testing.assert_allclose(k[:,2],[0,3,-3,3])
  np.testing.assert_allclose(k[:,1],[0,-.2,.2,-1/7])
  np.testing.assert_array_equal(channels(np.diff(np.ones((6,17)),axis=0)),np.zeros((17,3)))
 def test_gap(self):
  d=self.d;z=d[d>=self.c][:17]
  idx=d.searchsorted(z[6])
  self.ax[0][1][idx]=np.nan
  p=signals(self.ax,self.c,z);x,_=features(self.ax,z,p)
  self.assertEqual(list(x[:,0,0,0]),[0.]*6+[1.]+[0.]*6+[1.]*4)
  self.ax[0]=(np.delete(d,idx),np.delete(self.ax[0][1],idx))
  p=signals(self.ax,self.c,z);x,_=features(self.ax,z,p)
  self.assertEqual(list(x[:,0,0,0]),[0.]*6+[1.]+[0.]*6+[1.]*4)
 def test_future(self):
  d=self.d;z=d[d>=self.c][:57]
  p=signals(self.ax,self.c,z);x,_=features(self.ax,z,p)
  for j in (0,5,6,-1):
   s=z[j];q=z[z<=s]
   for ar in [[(d[d<s],y[d<s]) for d,y in self.ax],[(d,np.where(d>=s,999.,y)) for d,y in self.ax]]:
    xp=signals(ar,self.c,q)
    sub,_=features(ar,q,xp)
    np.testing.assert_array_equal(sub[-1],x[j])
 def test_gate(self):
  gate([True]*3+[False])
  with self.assertRaises(ValueError):gate([True]*2+[False]*2)
 def test_branch(self):
  import score613 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  prior={h:[] for h in H}
  d=self.d
  for a,b in [('2014-10-01','2015-01-01'),('2015-01-01','2015-04-01'),('2015-04-01','2015-05-01')]:
   c=np.datetime64(a);days=d[(d>=c)&(d<np.datetime64(b))]
   pack=signals(self.ax,c,days);X,_=features(self.ax,days,pack)
   for i,h in enumerate(H):
    x=X[:,:,:,i];xp=pack[1][:,:,i]
    F=forecast(x,xp,pack[2],train(prior[h],c,{},[]))
    np.testing.assert_allclose(np.log(F[:,:,2:]/xp[:,:,None]).sum(1),0.,atol=1e-10)
    r=archive(self.ax,days,h,x,xp)
    self.assertEqual(support(self.ax,days,h)[1],len(r))
    prior[h].extend(r)
    if a.startswith('2014'):continue
    import pandas as pd
    frame=pd.DataFrame([dict(date=s,ticker=NAMES[k],rv=y[j]) for k,(ds,y) in enumerate(self.ax) for j,s in enumerate(ds) if s in days])
    key=dict(branch='synthetic',block='2015Q1' if len(days)>31 else '2015')
    y=suite.split(key,days,frame,self.ax,None,F,h)
    suite.score(dict(**key,h=h),y,F,pack[3],days)
  suite.decisions()
  self.assertEqual(len(suite.dec),9)
if __name__=='__main__':unittest.main()

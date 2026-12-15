from core614 import *
from test610 import Ordered
import unittest
class Continuation(unittest.TestCase):
 def setUp(self):
  self.d=np.arange('2014-06-01','2015-05-01',dtype='datetime64[D]')
  self.c=np.datetime64('2014-10-01')
  self.ax=[(self.d,np.exp(-7+.35*np.sin((i+1)*np.arange(len(self.d))/6))) for i in range(17)]
 def test_lag(self):
  d=self.d;z=d[d>=self.c][:33];idx=d.searchsorted(z[6])
  self.ax[0][1][idx]=np.nan
  p=signals(self.ax,self.c,z);x,_,pairs,s=features(self.ax,z,p,True)
  self.assertTrue(x[6,0,0,0]);self.assertFalse(x[7,0,0,0])
  self.assertNotIn(z[6],s);self.assertEqual(z[-1],s[-1])
  self.ax[0]=(np.delete(d,idx),np.delete(self.ax[0][1],idx))
  p=signals(self.ax,self.c,z);x,_,pairs,s=features(self.ax,z,p,True)
  self.assertTrue(x[6,0,0,0]);self.assertFalse(x[7,0,0,0])
  self.assertNotIn(z[6],s)
 def test_future(self):
  d=self.d;z=d[d>=self.c][:57]
  p=signals(self.ax,self.c,z);x,_,q,at=features(self.ax,z,p,True)
  self.assertEqual(len(at),len(z)-1)
  for j in (0,1,6,-1):
   s=z[j];days=z[z<=s]
   for ar in [[(d[d<s],y[d<s]) for d,y in self.ax],[(d,np.where(d>=s,999.,y)) for d,y in self.ax]]:
    xp=signals(ar,self.c,days)
    sub,_,_,_=features(ar,days,xp)
    np.testing.assert_array_equal(sub[-1],x[j])
  for m,h in enumerate(H):
   nxt=p[1][2:,:,m]
   np.testing.assert_allclose(q[:-1,:,7,m],np.log(nxt/p[1][1:-1,:,m]),atol=2.e-14)
   np.testing.assert_allclose(q[:-1,:,8:,m],x[1:-1,:,1:,m]-x[2:,:,1:,m],atol=1.e-14)
   a,H0,v,*_=replay(self.ax,self.c)
   ix=d.searchsorted(z[1])-a[0]+1
   self.assertAlmostEqual(q[0,0,0,m],logf(H0[ix,:,0],v[0],h)-logf(H0[ix-1,:,0],v[0],h+1))
 def test_loss(self):
  z=np.sin(np.arange(2*17*14.)).reshape(2,17,14)
  np.testing.assert_allclose(project(z,'M')+project(z,'I'),z,atol=1.e-15)
  b=np.arange(6)/100.
  D=z[:,:,1:7];l=z[:,:,0]
  r=l-np.einsum('tni,i->tn',D,b)
  pred=np.exp(np.einsum('tni,i->tn',D,b))
  np.testing.assert_allclose(np.exp(l)/pred-np.log(np.exp(l)/pred)-1,np.expm1(r)-r,atol=1.e-14)
  for n,m,ok in [(4,12,True),(2,12,False),(4,7,False)]:
   if ok:gate([True]*n)
   else:
    with self.assertRaises(ValueError):gate([True]*min(n,4)+[False]*(4-min(n,4))) if n<4 else gate([True]*m+[False]*(12-m))
 def test_branch(self):
  import score614 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  prior={h:[] for h in H};pairs={h:[] for h in H};d=self.d
  for a,b in [('2014-10-01','2015-01-01'),('2015-01-01','2015-04-01'),('2015-04-01','2015-05-01')]:
   c=np.datetime64(a);days=d[(d>=c)&(d<np.datetime64(b))]
   pack=signals(self.ax,c,days);X,_,Q,at=features(self.ax,days,pack,True)
   for i,h in enumerate(H):
    x=X[:,:,:,i];xp=pack[1][:,:,i]
    if pairs[h]:
     beta=train(prior[h],pairs[h],c,{},[])
     short=[tuple(s[:21] for s in pairs[h][0])]
     for rows,p in [(prior[h],short),(prior[h][:21],pairs[h])]:
      self.assertTrue(all(not v.any() for v in train(rows,p,c,{},[]).values()))
     F=forecast(x,xp,pack[2],beta)
    r=archive(self.ax,days,h,x,xp)
    self.assertEqual(support(self.ax,days,h)[1:3],(len(r),len(at)))
    prior[h].extend(r);pairs[h].append((Q[:,:,:,i],at,x[days.searchsorted(at),:,1:]))
    if a.startswith('2014'):continue
    import pandas as pd
    frame=pd.DataFrame([dict(date=s,ticker=NAMES[k],rv=y[j]) for k,(ds,y) in enumerate(self.ax) for j,s in enumerate(ds) if s in days])
    key=dict(branch='synthetic',block='2015Q1' if len(days)>31 else '2015')
    y=suite.split(key,days,frame,self.ax,None,F,h)
    suite.score(dict(**key,h=h),y,F,pack[3],days)
  suite.decisions()
  self.assertEqual(len(suite.dec),9)
if __name__=='__main__':unittest.main()

from core617 import *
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
  import score617 as suite
  suite.ledger=[];suite.groups=[];suite.splits=[];suite.dec=[]
  past={h:[] for h in H};mem={h:[] for h in H};prior={h:[] for h in H};pairs={h:[] for h in H};d=self.d
  for a,b in [('2014-10-01','2015-01-01'),('2015-01-01','2015-04-01'),('2015-04-01','2015-05-01')]:
   c=np.datetime64(a);days=d[(d>=c)&(d<np.datetime64(b))]
   pack=signals(self.ax,c,days);X,_,Q,at=features(self.ax,days,pack,True)
   for i,h in enumerate(H):
    x=X[:,:,:,i];xp=pack[1][:,:,i]
    if pairs[h]:
     beta=direct(prior[h],pairs[h],c,{},[])
     short=[tuple(s[:21] for s in pairs[h][0])]
     for rows,p in [(prior[h],short),(prior[h][:21],pairs[h])]:
      self.assertFalse(direct(rows,p,c,{},[]).any())
     F=output(x,xp,pack[2],beta,mem[h],c,{},[],past[h],[])
     past[h].append(shockarchive(self.ax,days,h,x,F))
     mem[h].extend(mature(self.ax,days,h,x,F,{},[]))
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
class Marginals(unittest.TestCase):
 def test_equal(self):
  for q in [[0.,7.,-4.,3.],[0.,7000.,9000.,16000.],[0.,-999.,-2000.,-2999.]]:
   d,e,p,w=attribution(np.array(q),1.)
   for i in [1,4,6,8]:np.testing.assert_allclose(w[i],w[0],atol=1.e-14)
   self.assertAlmostEqual(sum(p),1.)
 def test_coupled(self):
  d,e,p,w=attribution(np.array([0.,-1.,2.,-3.]),2.)
  self.assertGreater(np.linalg.norm(w[4]-w[8]),1.e-4)
  np.testing.assert_allclose(w[8],[p[1]+p[3],p[2]+p[3]])
  np.testing.assert_allclose(w[6],np.minimum(w[0],w[1]))
 def test_algebra(self):
  m=.12;i=-.3;y=np.linspace(.1,10.,44)
  def loss(a):return y*np.exp(-a)-np.log(y)+a-1
  d=loss(0)-loss(m);e=loss(i)-loss(i+m)
  z=loss(0)-loss(i);r=loss(m)-loss(i+m)
  np.testing.assert_allclose((d+e+z+r)*.5,loss(0)-loss(i+m),atol=1.e-14)
  np.testing.assert_allclose(d-e,y*np.expm1(-i)*np.expm1(-m),atol=1.e-14)
  self.assertTrue((loss(.3*m+.7*i)<=.3*loss(m)+.7*loss(i)).all())
 def test_cold(self):
  x=np.ones((1,17,7));B=x[:,:,0].copy();b=np.full(6,.05)
  mem=[(i,i+1,np.array([0.,i,-i,i])) for i in range(22)]
  for n in (0,21,22):
   t=[]
   f=combine(x,B,B,b,mem[:n],23,{},t)
   self.assertEqual(t[0]['Pm'],.5 if n>=22 else 0.)
   self.assertEqual(bool((f[:,:,5:]==1).all()),n<22)
  for wrong in [mem+mem[:1],mem+[(22,23,np.zeros(4))]]:
   with self.assertRaises(AssertionError):combine(x,B,B,b,wrong,23,{},[])
  x[:]=0
  t2=[];combine(x,B,B,b,mem,23,{},t2)
  self.assertEqual(t,t2)
class Shock(unittest.TestCase):
 def test_depth(self):
  v=np.array([5,6,5,5,7,9,7]);i=np.array([1,1,3,4,1,1,2])
  e=np.array([1.,2.,3.,1.,7.,0.,7.]);a,b=depth(v,i,e)
  np.testing.assert_array_equal(a,[1,0,1,1,7,0,7])
  np.testing.assert_array_equal(b,[0,2,2,0,0,0,0])
  i[2]=1
  with self.assertRaises(ValueError):depth(v,i,e)
 def test_unequal_calendar(self):
  ax=[(np.array([1,2,4,5]),np.array([1,7,9,1])),(np.array([1,3,4,5]),np.array([2,8,7,0]))]
  X=np.ones((5,2,7));F=np.ones((5,2,15));F[:,:,2:4]=2.
  t=shockarchive(ax,np.arange(1,6),1,X,F)[3]
  self.assertEqual((t['dates'],t['rows'],t['shared'],t['private']),(3,4,2,3))
  np.testing.assert_array_equal(t['single'],4.)
 def test_boundary(self):
  v=i=np.arange(4);t=summary(v,i,np.zeros(4),np.zeros((4,2)))
  for n in (21,22):
   w,_=stress([(1,23,n,t)],24,np.zeros(2),1.,n)
   for r in w:np.testing.assert_array_equal(w[r],float(n==22)/2)
  with self.assertRaises(AssertionError):stress([(1,24,21,t)],24,np.zeros(2),1.,21)
 def test_duality(self):
  v=np.array([1,1,2,3,3]);i=np.array([0,2,0,0,2]);e=np.array([6.,1.,4.,5.,4.])
  u=np.array([[.4,-.05],[-.3,-.4],[.2,.3],[.03,-.3],[.18,.1]])
  c,l=depth(v,i,e);t=summary(v,i,e,u)
  for j in range(2):
   a=u[:,j]
   self.assertAlmostEqual(t['single'][j],max([0]+[sum(a*e*(v==d)) for d in v]))
   self.assertAlmostEqual(abs(t['coherent'][j]),max(sum(h*c*a) for h in (-1,1)))
   d=-a*l/np.linalg.norm(a*l)
   self.assertAlmostEqual(np.linalg.norm(d),1.)
   self.assertAlmostEqual(t['norm'][j],-sum(d*a*l))
   z=-np.log1p(-a);r=e+4
   np.testing.assert_allclose(r*(1-np.exp(-z))-z,4*a-z+e*a)
 def test_joint_support(self):
  days=np.datetime64('2015-01-01')+np.arange(26);ax=[(days,np.ones(26)) for i in range(17)]
  for i,s,r in [(2,1,9),(3,1,7),(15,5,12),(8,9,6),(0,18,8),(12,18,5)]:ax[i][1][s]=r
  X=np.ones((26,17,7));X[:,:,2]=np.linspace(-1.,1.,17)
  b=np.array([.15,.3,0.,0.,0.,0.]);base=np.ones((26,17))
  B=np.exp(.1*b[0]+.8*b[1]*X[:,:,2])
  f=output(X,base,B,b,[],0,{},[],[],[])
  mem=mature(ax,days,1,X,f,{},[])
  past=[shockarchive(ax,days,1,X,f)];w=[]
  out=output(X[:1],base[:1],B[:1],b,mem,days[-1]+1,{},w,past,[])
  ratios={'B':[.1,.8],'XP':[0,0],'M':[1,0],'I':[0,1],'T':[1,1]}
  for r in RULES[5:]:ratios[r]=[w[0][r+'m'],w[0][r+'i']]
  print('synthetic weights',ratios)
  for l in 'CLD':
   r=l+'R'
   for ref in RULES[:9]+[l+'K']:
    self.assertGreater(np.linalg.norm(np.subtract(ratios[r],ratios[ref])),1.e-10)
    self.assertGreater(np.max(abs(out[:,:,RULES.index(r)]-out[:,:,RULES.index(ref)])),1.e-10)
  self.assertEqual(len(RULES)*18*3,810)
if __name__=='__main__':unittest.main()

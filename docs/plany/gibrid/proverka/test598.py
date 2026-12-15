from core598 import *
from test597 import Options,Revision,Check
import unittest
class Shape(unittest.TestCase):
 def setUp(self):
  self.x=np.linspace(-.75,.95,30)
  self.f=.005*np.exp(np.outer(self.x,A))
  self.y=self.f*(1+A*.75)
 def test_formula(self):
  for a in (None,A,BEND,TILT['P'],TILT['H']):
   for y in (self.y,self.y*0):
    fn=objective(self.x,self.f,y,a)
    b=.5;u=.00001
    cost=lambda q:fsum((y.sum(1)/self.f.sum(1))*np.exp(-q*self.x)+q*self.x)+11*q*q if a is None else -fsum((y/self.f.sum(1)[:,None]*np.log(probabilities(self.f,self.x,q,a))).ravel())+11*q*q
    g,cur=fn(b)
    self.assertAlmostEqual(g,(cost(b+u)-cost(b-u))/(2*u),places=7)
    self.assertAlmostEqual(cur,(fn(b+u)[0]-fn(b-u)[0])/(2*u),places=7)
    beta,r=fit(self.x,self.f,y,a)
    self.assertLessEqual(r,1e-9)
    self.assertGreaterEqual(fn(beta)[1],22)
 def test_cold(self):
  for n in (21,22):
   x=self.x[:n]
   self.assertEqual(fit(x,self.f[:n],self.y[:n],A)[0]==0,n==21)
   self.assertEqual(fit(x*0,self.f[:n],self.y[:n],A)[0],0.)
 def test_false_order(self):
  np.testing.assert_array_equal(np.sort(PERM),np.arange(N))
  self.assertEqual(list(PERM[:4]),[0,12,1,13])
  self.assertEqual(PERM[-1],11)
  for key,base in [('P',A),('H',BEND)]:
   self.assertAlmostEqual(sum(TILT[key]),0.)
   self.assertAlmostEqual(np.linalg.norm(TILT[key]),np.linalg.norm(base))
 def test_individual(self):
  f=np.repeat(self.f[:,None,:],17,axis=1)
  x=np.repeat(self.x[:,None],17,axis=1)
  b=np.linspace(-2.,2.,17)
  for k,a in TILT.items():
   z=apply(f,x,b,a)
   for i in range(17):np.testing.assert_array_equal(z[:,i],apply(self.f,self.x,b[i],a))
 def test_mass(self):
  for k in VARS:
   np.testing.assert_array_equal(apply(self.f,self.x,0,TILT.get(k)),self.f)
  for k,a in TILT.items():
   val=apply(self.f,self.x,.41,a)
   np.testing.assert_allclose(val.sum(1),self.f.sum(1),rtol=1e-14)
   self.assertGreater(np.dot((val-self.f)[-1],a),0)
   self.assertLess(np.dot((val-self.f)[0],a),0)
   m=apply(self.f,self.x,.9,None)
   interact(self.y,self.f,m,val,m*val/self.f)
 def test_no_calendar(self):
  d=np.arange('2014-06-01','2014-10-25',dtype='datetime64[D]');c=np.datetime64('2014-10-01')
  dates=d[d>=c]
  ax=[(d,np.exp(-7+.35*np.sin((i+1)*np.arange(len(d))/6))) for i in range(17)]
  pan={d0:np.arange(1.,52.) for d0 in d}
  pack=signals(ax,c,dates,pan)
  for j in (0,-1):
   s=dates[j]
   cut=[(d0[d0<s],y[d0<s]) for d0,y in ax]
   alt=[(d0,np.where(d0>=s,9876.,y)) for d0,y in ax]
   for ar,ix in [(cut,{k:v for k,v in pan.items() if k<s}),(alt,{k:np.where(k>=s,99.,v) for k,v in pan.items()})]:
    sub=signals(ar,c,dates[[j]],ix)
    for x,y in zip(pack,sub):np.testing.assert_array_equal(x[j],y[0])
  self.assertEqual(len(archive(ax,dates,pack)[0][-1]),2)
  ax[0][1][-2]=0.;self.assertEqual(len(archive(ax,dates,pack)[0][-1]),2)
  ax[0][1][-2]=np.nan;self.assertEqual(len(archive(ax,dates,pack)[0][-1]),0)
  delday=[(np.delete(dd,-5),np.delete(y,-5)) for dd,y in ax]
  self.assertEqual(len(archive(delday,dates,pack)[1][-1]),1)
  allp=paths(pack[0],pack[2],{k:0. for k in VARS})
  for h in H:
   lev=levels(pack[3],pack[2],allp,h)
   for j in range(1,len(RULES)):np.testing.assert_array_equal(lev[:,:,j],pack[2][:,:,h])
if __name__=='__main__':unittest.main()

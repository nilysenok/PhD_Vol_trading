from core597 import *
from test596 import Revision,Check
import unittest
class Options(unittest.TestCase):
 def setUp(self):
  self.d=np.arange('2014-06-01','2014-10-25',dtype='datetime64[D]')
  self.c=np.datetime64('2014-10-01')
  self.ax=[(self.d,np.exp(-7+.35*np.sin((i+1)*np.arange(len(self.d))/6))) for i in range(17)]
  self.pan={d:np.arange(1.,52.) for d in self.d}
  self.dates=self.d[self.d>=self.c]
 def test_shape(self):
  z=np.exp(np.linspace(-4,2,51))
  a,t,v=rvi(z);a2,t2,v2=rvi(z*8.)
  self.assertAlmostEqual(a2-a,2*log(8))
  self.assertAlmostEqual(t,t2);self.assertAlmostEqual(v,0.);self.assertAlmostEqual(v2,0.)
  for x in (z[:-1],z*0,z*np.nan):
   with self.assertRaises(ValueError):rvi(x)
 def test_exact_grid(self):
  t=pd.date_range('2014-09-10 10:00',periods=51,freq='10min')
  frame=pd.DataFrame({'begin':t,'end':t+pd.Timedelta(seconds=599),'close':2.})
  self.assertEqual(len(grid(frame)),1)
  frame.loc[10,'end']+=pd.Timedelta(seconds=1)
  self.assertEqual(len(grid(frame)),0)
  self.assertEqual(len(grid(frame.iloc[1:])),0)
  frame.loc[1,'close']=-1
  with self.assertRaises(AssertionError):grid(frame)
 def test_group(self):
  today=self.dates[:1];pos=self.d.searchsorted(self.c)
  def thin(n):
   a=[(np.delete(d,pos-1),np.delete(y,pos-1)) if i<n else (d,y) for i,(d,y) in enumerate(self.ax)]
   return signals(a,self.c,today,self.pan)
  x,m,*_=thin(4)
  self.assertEqual(x[0,6,1],.75);self.assertEqual(m[0,6,2]&(1<<6),0)
  self.assertFalse(np.isfinite(thin(5)[0][0,6]).any())
  for drop in (1,2):
   x,m,*_=signals(self.ax,self.c,today,{k:v for k,v in self.pan.items() if k!=self.c-drop})
   self.assertTrue(np.isnan(x).all());self.assertTrue((m[:,:,3]==16).all())
 def test_horizon(self):
  x,m,f,*_=signals(self.ax,self.c,self.dates,self.pan)
  first,st,v,*_=replay(self.ax,self.c);i=self.d.searchsorted(self.c)-first[0]
  self.assertAlmostEqual(f[0,0,2],np.exp(logf(st[i,:,0],v[0],23)))
  self.assertAlmostEqual(x[0,0,5],g(logf(st[i,:,0],v[0],1)-logf(st[i,:,0],v[0],23)))
 def test_zero_and_gap(self):
  self.ax[0][1][-25]=0.;self.ax[1][1][-25]=np.nan
  x,m,*_=signals(self.ax,self.c,self.dates,self.pan)
  self.assertTrue(np.isfinite(x[0,0]).all());self.assertTrue(np.isnan(x[0,1]).all())
  self.assertTrue((m[0,1,2:]==0).all())
 def test_cut(self):
  full=signals(self.ax,self.c,self.dates,self.pan)
  for j in (0,-1):
   s=self.dates[j]
   cut=[(d[d<s],y[d<s]) for d,y in self.ax]
   rep=[(d,np.where(d>=s,9999,y)) for d,y in self.ax]
   for A,P in [(cut,{k:v for k,v in self.pan.items() if k<s}),(rep,{k:(v if k<s else 999*v) for k,v in self.pan.items()})]:
    sub=signals(A,self.c,self.dates[[j]],P)
    for x,y in zip(full,sub):np.testing.assert_array_equal(x[j],y[0])
 def test_quarter(self):
  pack=signals(self.ax,self.c,self.dates,self.pan)
  self.assertEqual(len(archive(self.ax,self.dates,pack,22)[0][2]),2)
  d=self.d
  with self.assertRaises(AssertionError):archive(self.ax,d[-25:],signals(self.ax,self.c,d[-25:],self.pan),1)
 def test_gain(self):
  y=np.array([[2.,1.],[2.,4.]])
  f=np.ones_like(y);u=np.array([[2.,2.],[1.,.5]])
  a,b,up,bad=gains(y,f,u)
  self.assertEqual(up.sum(),2);self.assertEqual(bad.sum(),1)
  np.testing.assert_allclose((a+b)*34,y/f-y/u+np.log(f/u),atol=1e-14)
if __name__=='__main__':unittest.main()

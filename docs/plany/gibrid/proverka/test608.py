from core608 import *
from test597 import Check,Revision,Options
import unittest
class Strip(unittest.TestCase):
 def setUp(self):
  self.d=np.arange('2014-06-01','2015-02-01',dtype='datetime64[D]')
  self.c=np.datetime64('2014-10-01')
  self.ax=[(self.d,np.exp(-7+.35*np.sin((i+1)*np.arange(len(self.d))/6))) for i in range(17)]
  self.pan={d:np.arange(1.,52.)*(1+int(d.astype(int))%3) for d in self.d}
  self.dates=self.d[self.d>=self.c]
 def test_truncate(self):
  full=signals(self.ax,self.c,self.dates,self.pan)
  for j in (0,3,-1):
   s=self.dates[j]
   cut=[(d[d<s],y[d<s]) for d,y in self.ax]
   rep=[(d,np.where(d>=s,9999,y)) for d,y in self.ax]
   for A,P in [(cut,{k:v for k,v in self.pan.items() if k<s}),(rep,{k:(v if k<s else 999*v) for k,v in self.pan.items()})]:
    sub=signals(A,self.c,self.dates[[j]],P)
    for x,y in zip(full,sub):np.testing.assert_array_equal(x[j],y[0])
  self.assertFalse(full[7][:3].any());self.assertTrue(full[7][3:].all())
  for d in self.dates[:3]:
   q=self.pan.copy();del q[d]
   self.assertTrue((signals(self.ax,self.c,self.dates[[3]],q)[1]==0).all())
 def test_mask(self):
  i=self.d.searchsorted(self.c)+1
  for j in range(4):self.ax[j][1][i]=0 if j%2 else np.nan
  pack=signals(self.ax,self.c,self.dates[[3]],self.pan)
  self.assertTrue(pack[7][0,5]);self.assertEqual(pack[1][0,5],2**17-16-32)
  self.ax[4][1][i]=0
  pack=signals(self.ax,self.c,self.dates[[3]],self.pan)
  self.assertFalse(pack[7][0,5]);self.assertEqual(pack[1][0,5],2**17-32-32)
  self.assertEqual(pack[1][0,4],0)
 def test_own_gap(self):
  d,y=self.ax[0];k=d.searchsorted(self.c)+1
  self.ax[0]=np.delete(d,k),np.delete(y,k)
  full=signals(self.ax,self.c,self.dates[[4]],self.pan)
  self.assertEqual(full[1][0,0],0);self.assertEqual(full[1][0,1],(1<<17)-4)
 def test_k(self):
  st=[-1,.7,.1,.02,.1];v=.03
  a,b,t=strip(st,v)
  self.assertAlmostEqual(b-a,(forecast(st,v,23)-forecast(st,v,0))/23)
  uv=np.array([[2,3],[3,4],[4,5.]])
  x,w=compose([1.,1.,1.],uv,np.zeros(3))
  self.assertEqual(w[1],0);self.assertNotEqual(w[2],0)
  self.assertTrue((x[-5:]==0).all())
  np.testing.assert_array_equal(x,compose([8.,8.,8.],uv*2,np.zeros(3))[0])
 def test_branch(self):
  cut=np.datetime64('2015-01-01')
  train=[(d[d<cut],y[d<cut]) for d,y in self.ax];days=self.dates[self.dates<cut]
  tx=signals(train,self.c,days,self.pan)
  live=signals(self.ax,cut,self.dates[self.dates>=cut],self.pan)
  for j,h in enumerate(H):
   rows=archive(train,days,tx,h)
   trained0=trained({h:[rows]},h,{},cut,[])
   pred=prediction(live[0],live[2][:,:,j],live[3],trained0)
   self.assertEqual(pred.shape,(31,17,23))
   np.testing.assert_array_equal(pred[:,:,8],pred[:,:,15])
   self.assertTrue((pred[:3,:,2:]==pred[:3,:,1,None]).all())
  v0=days[8];train[0][1][train[0][0]==v0]=np.nan
  tx=signals(train,self.c,days,self.pan);rows=archive(train,days,tx,1)
  self.assertIn(v0,rows[0][3]);self.assertNotIn(v0,rows[0][2])
  for n in (21,22):
   b,r,norm=solve(np.ones((n,2)),np.full(n,2.))
   self.assertEqual(r,1);self.assertEqual(bool(b.any()),n==22)
if __name__=='__main__':unittest.main()

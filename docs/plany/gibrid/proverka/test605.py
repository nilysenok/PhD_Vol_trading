import unittest
from test603 import Severity,Check,Odds,Repeat
from core605 import *
def example(n):
 idx=np.arange(n);mid=idx%2;end=(idx//2)%2;x=idx%3==0
 return .5+end,x,mid,end
class Bridge(unittest.TestCase):
 def test_equal(self):
  stats,info,b=estimate(*example(48),'F')
  self.assertEqual(stats['r'],stats['l'])
  np.testing.assert_array_equal(b[:,0],1.)
 def test_margin(self):
  for n in (0,21,22):
   args=example(n)
   for sig in 'FRL':
    stat,cell,f=estimate(*args,sig)
    self.assertEqual(stat['ready'],n==22)
    for index in range(4):
     test=[a.copy() for a in args]
     if index==0:test[0][:]=1.;test[3][:]=0
     else:test[index]=test[index]*0
     if index==3:test[0]=np.ones(n)
     self.assertFalse(estimate(*test,sig)[0]['ready'])
 def test_shape(self):
  K=np.arange(-1,8)
  for s in 'FRL':
   a=feature(K,s)
   self.assertEqual(a[0],-1)
   for i,x in enumerate(a[1:]):
    M,J,W=map(int,f'{i:03b}')
    self.assertEqual(x,dict(F=M^W,R=M,L=W)[s])
   stat,cell,f=estimate(*example(101),s)
   for r in cell:self.assertAlmostEqual(r['direct'],r['full'])
   xp=np.ones(9);issued,_=issue(xp,np.column_stack([K,K]),s,(stat,cell,f))
   np.testing.assert_array_equal(issued[:,0],issued[:,4])
   np.testing.assert_array_equal(issued[0],1.)
 def test_w(self):
  d=np.arange('2014-01-01','2015-04-04',dtype='datetime64[D]');c=np.datetime64('2015-01-01','D')
  axes=[]
  for i in range(17):
   ds=np.delete(d,d.searchsorted(c)+i)
   y=1.+np.sin(np.arange(len(ds))/(2+i))*.1
   if i==3:y[ds==np.datetime64('2015-01-20')]=np.nan
   if i==1:y[ds==np.datetime64('2015-01-20')]=0.
   axes.append((ds,y))
  dates=d[(d>=c)&(d<np.datetime64('2015-04-01'))]
  pack=signals(axes,c,dates)
  X=np.ones((len(dates),17,2,3),int)
  f=midpoint(axes,c,dates)
  for h,lag in [(1,0),(5,2),(22,10)]:
   ar=outcomes(axes,dates,pack,X,h,f)
   for i,(s,v,z,k,w,y,fj,m,end) in enumerate(ar):
    ds=axes[i][0]
    np.testing.assert_array_equal(ds[ds.searchsorted(s)+lag],w)
    self.assertTrue((v<np.datetime64('2015-04-01')).all())
    if i in (1,3):self.assertEqual(m[w==np.datetime64('2015-01-20')].item(),0 if i==1 else -1)
  day=dates[7];cut=[(dd[dd<day],yy[dd<day]) for dd,yy in axes]
  np.testing.assert_array_equal(f[7],midpoint(cut,c,dates[[7]])[0])
  for dd,yy in axes:yy[dd>=day]=90.
  np.testing.assert_array_equal(f[7],midpoint(axes,c,dates[[7]])[0])
if __name__=='__main__':unittest.main()

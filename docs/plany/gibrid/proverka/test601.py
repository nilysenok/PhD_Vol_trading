import unittest
from test592 import Check
from core601 import *
def quarter0(n=22,start=0):
 v=np.datetime64('2014-10-04')+start+np.arange(n)
 s=np.tile(v[:,None],(1,17))-2
 rng=np.random.default_rng(start)
 x=rng.random(s.shape)
 z=rng.random(s.shape)>.5
 return v,s,rng.random(s.shape)*5,x,z
class Repeat(unittest.TestCase):
 def test_half(self):
  earlier=quarter0()
  self.assertIsNone(fit([earlier]))
  self.assertIsNone(fit([earlier,quarter0(21,92)]))
  self.assertIsNotNone(fit([earlier,quarter0(22,92)]))
 def test_alignment(self):
  d=np.arange('2015-01-01','2015-04-04',dtype='datetime64[D]')
  ax=[(d,np.ones(len(d))) for _ in NAMES]
  ax[1]=(np.delete(d,1),np.ones(len(d)-1))
  ax[3][1][3]=np.nan
  pack=(np.ones((len(d),17),bool),np.ones((len(d),17,3)),None,None)
  v,s,*_=joint(ax,d[:-3],pack,1)
  self.assertEqual(v[0],d[2]);self.assertEqual(s[0,1],d[0]);self.assertEqual(s[0,2],d[1])
  self.assertFalse(d[3] in v);self.assertTrue(d[4] in v);self.assertEqual(v[-1],d[-4])
 def test_support(self):
  a=quarter0();b=quarter0(22,92)
  a[-1][:,1]=False;b[-1][:,3]=True
  mat,m,g=fit([a,b])
  self.assertEqual(m['eligible'].sum(),15)
  self.assertEqual(m['shift'][0],m['eta'][2])
  self.assertEqual(m['shift'][2],m['eta'][4])
  self.assertEqual(m['shift'][-1],m['eta'][0])
 def test_zeros(self):
  a=quarter0();b=quarter0(22,92)
  for t in (a,b):t[-1][:]=False;t[2][:]=0
  mat,m,g=fit([a,b])
  np.testing.assert_array_equal(mat,g['g'])
  self.assertEqual(g['theta'],0.);self.assertEqual(g['slam'],0.)
 def test_identity(self):
  a=quarter0();b=quarter0(22,92)
  for t in (a,b):t[2][:]=np.linspace(.1,2.,17)
  mat,m,g=fit([a,b]);self.assertAlmostEqual(g['lam'],1)
  self.assertEqual(agree(m['A'],-m['A'])[3]['lam'],0)
  self.assertEqual(agree(m['A'],-2*m['A'])[3]['lam'],0)
 def test_mirror(self):
  mat,m,g=fit([quarter0(),quarter0(22,92)])
  self.assertAlmostEqual(np.dot(m['perp'],m['T']),0)
  vals=mat[0,:,5]*mat[0,:,6]/m['R']**2
  np.testing.assert_allclose(vals,vals[0])
  r=np.array([[.4,1.3,4.]])
  factor=np.array([[.66,1.,1.4]])
  np.testing.assert_allclose(r-1-np.log(r)-(r/factor-1-np.log(r/factor)),r*(1-1/factor)-np.log(factor))
 def test_prefix(self):
  d=np.arange('2014-01-01','2015-01-12',dtype='datetime64[D]')
  ax=[(d,np.exp(np.sin(np.arange(len(d))*(i+1)))) for i in range(17)]
  c=d[-12];dates=d[-12:-2]
  out=signals(ax,c,dates)
  cut=signals([(d[:-3],y[:-3]) for d,y in ax],c,dates)
  for _,y in ax:y[-3:]=33.
  alt=signals(ax,c,dates)
  for x,y,z in zip(out,cut,alt):
   np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(x,z)
  xx=issue(out,None,5)
  for j in range(2,14):np.testing.assert_array_equal(xx[:,:,j],xx[:,:,1])
if __name__=='__main__':unittest.main()

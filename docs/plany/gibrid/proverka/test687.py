from core687 import *
import unittest,pandas as pd
def toy():
 ds=pd.bdate_range('2015-01-01','2017-12-31').to_numpy(dtype='datetime64[D]')
 cal=[np.delete(ds,80+2*i) for i in range(17)]
 rng=np.random.default_rng(445)
 prices=rng.lognormal(size=(len(ds),17,3));alt=rng.lognormal(size=prices.shape)
 return ds,cal,prices,alt
class Trials(unittest.TestCase):
 def test_branch(self):
  ds,cal,xp,t=toy()
  w=inputs(xp,t);prior=None
  for y in (2016,2018):
   for cut in [*pd.period_range('2015Q1',str(y-1)+'Q4',freq='Q'),pd.Period(y,freq='Y')]:
    c=np.datetime64(cut.start_time,'D')
    row,v,ok=support(ds,cal,c,w)
    if not len(v):assert not row['active'];continue
    short=[a[a<c] for a in cal];n=len(v)
    u=ds[:n]
    np.testing.assert_equal(w[:n],inputs(xp[:n],t[:n]))
    a=xp.copy();a[n:]*=11
    np.testing.assert_equal(w[:n],inputs(a,t)[:n])
    row2,v2,ok2=support(u,short,c,w[:n])
    assert row==row2 and row['active']
    np.testing.assert_equal(v,v2)
    axes=[(axis,np.arange(len(axis),dtype=float)%11) for axis in short]
    r=outcomes(axes,v[ok],xp[:n][ok])
    assert (r==0).any()
    assert not (v[:,3]==BAD).any() and np.isnat(v[-1]).all()
    if prior and n>=len(prior[0]):
     p0,p1,p2=prior
     mask=~np.isnat(p0)
     np.testing.assert_equal(v[:len(p0)][mask],p0[mask])
     np.testing.assert_equal(r[:len(p2)] if np.array_equal(ok[:len(p1)],p1) else outcomes(axes,v[:len(p1)][p1],xp[:len(p1)][p1]),p2)
    prior=(v,ok,r)
    stats,g=geometry(r,w[:n][ok])
    assert g.shape==(4,17,3,4) and len(stats)==4
 def test_calendar(self):
  ds,cal,xp,t=toy()
  v=labels(ds,cal,ds[250])
  for i,d in enumerate(cal):
   for k,h in enumerate(H):
    for j in range(len(v)):
     a=d.searchsorted(ds[j])
     if d[a]!=ds[j] or d[a+h]>=ds[250] or (i==3 and d[a+h]==BAD):
      assert np.isnat(v[j,i,k])
     else:assert v[j,i,k]==d[a+h]
  assert np.any((v[:,0,2]!=v[:,1,2]) & ~np.isnat(v[:,0,2]) & ~np.isnat(v[:,1,2]))
 def test_mix(self):
  ds,cal,xp,t=toy()
  v=labels(ds,cal,ds[250]);ok=~np.isnat(v).any((1,2))
  d=ds[:len(v)][ok]
  assert np.all(v[ok]>d[:,None,None])
  bad=v[ok][::-1]
  assert np.any(bad<=d[:,None,None])
  for value in (0,-1,np.nan):
   a=xp.copy();a[0,0,0]=value
   with self.assertRaises(AssertionError):inputs(a,t)
 def test_components(self):
  L=graphs()
  m,h=np.indices((17,3))
  z=(m-8)*(h-1)
  for k,r in enumerate([np.ones_like(m),m-8,h-1,z]):
   y=np.einsum('kij,j->ki',L,r.ravel())
   eq(y,LAM[:,k,None]*r.ravel()[None,:])
  r=np.ones((4,17,3));stat,g=geometry(r,inputs(r,r))
  assert np.max(abs(g))<1.e-12
  for row in stat:
   assert np.isnan(row['cosK']) and np.isnan(row['peak'])
 def test_pair(self):
  m,n=5.,3.
  f=lambda d:m*np.logaddexp(0.,-d)+n*np.logaddexp(0.,d)
  eq((f(1e-5)-f(-1e-5))/2.e-5,(n-m)/2)
  r=np.random.default_rng(137).uniform(size=(4,17,3))
  w=inputs(r,r)
  rows,g=geometry(r,w)
  assert abs(g[0,:,:,0]).max()>1.e-12 and max(row['one'] for row in rows)<1.e-20
if __name__=='__main__':unittest.main()

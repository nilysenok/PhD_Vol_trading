from run718 import *
from test716 import End,K714
import unittest
class K721(unittest.TestCase):
 def test_boundary(self):
  r=np.array([[9,0,2,8,7,9,0,0,2,8,9,3,2,-1,4,0]])
  p=np.array([[0,1,1,4,5,5,4,5,0,0,5,0,1,1,1,1]])
  q=np.array([[1,4,16,17,21,0,2,2,0,0,6,0,0,1,-1,1]])
  h=np.full_like(q,8);h[0,15]=0
  z=classify(r,p,q,h)
  self.assertEqual(z[0,:,0].tolist(),[1,1,2,2,3,0,0,0,0,0,3,0,0,4,4,4])
  self.assertEqual(z[0,:,1].tolist(),[1,0,1,2,3,0,0,0,0,0,0,0,0,4,4,4])
  self.assertEqual(z[0,:,2].tolist(),[1,2,3,3,3,2,0,1,0,0,0,0,3,4,4,4])
  for i in [2,3,5]:
   a=p.copy();a[0,i]=-1
   assert np.all(classify(r,a,q,h)[0,i]==4)
  p[:]=1;q[:]=1;q[0,0]=4;p[0,14]=-1
  assert not classify(r,p,q,h)[0,:13,2].any()
 def test_perm(self):
  rng=np.random.default_rng(42)
  a=rng.integers(-1,20,(4,300,16))
  z=classify(*a);j=rng.permutation(16)
  np.testing.assert_equal(classify(*a[:,:,j]),z[:,j])
  x=rng.integers(0,3,len(z))
  for k in range(3):
   row=describe(x,z[:,:,k]);assert row==describe(x,z[:,j,k])
   for tag,weights in [('d',[0,-1,1,0,0]),('e',[0,1,1,1,0])]:
    b=np.asarray(weights)[z[:,:,k]]
    assert abs(b[x==1].mean()-b[x==0].mean()-row[tag])<1.e-14
  assert tables(z)['unknown']==(z[:,:,0]==4).sum()
 def test_both(self):
  for y in (2016,2018):
   d=np.arange('2014-06-01',f'{y+1}-01-01',4,dtype='datetime64[D]')
   d=np.unique(np.r_[d,BAD]);rng=np.random.default_rng(7)
   ax=[]
   for i,name in enumerate(NAMES):
    t=d if i!=0 else np.delete(d,[95,96])
    v=rng.exponential(size=len(t));v[::17]=0
    if name=='IRAO':v[t==BAD]=np.nan
    ax.append((t,v))
   tables=run(ax,y,'fake')
   assert len(tables['gate'])==9
   change=[(t,np.where(t>=d[83],42.,v)) for t,v in ax]
   for u,v in zip(morning(ax,d[46:84]),morning(change,d[46:84])):np.testing.assert_equal(u,v)
   for frame in label_times(ax,d[45:90],d[90]):
    h,a,i,v,*rest=frame
    assert (v<d[90]).all()
    if h==1:assert ((i==NAMES.index('IRAO'))&(d[45:90][a]==BAD)).any()
if __name__=='__main__':unittest.main()

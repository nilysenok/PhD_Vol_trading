from core772 import *
from core771 import codes
import unittest
def toy(kind):
 data=[]
 for i in [-2,0,2]:
  for u in [-1,1]:
   for v in [-1,1]:
    a=(i+u)*U//10;b=(i+v)*U//10
    q=codes([a,b,a,b]*4)
    if kind in ('aff','shared'):q=codes([i*U//10]*16)
    r=U+dict(aff=i,cur=i*i,spread=u-v,shared=i)[kind]*U//10
    data.append((i,q,r))
 return data
class Tests(unittest.TestCase):
 def test_quadrants(self):
  from itertools import product
  data=[]
  for i in [-2,0,2]:
   for w in product([-1,1],repeat=4):
    row=[(i+w[(j%2)+2*(j//8)])*U//10 for j in range(16)]
    data.append((i,codes(row),U+i*U//10))
  z=estimate(data)[0]
  assert abs(z['beta']-1)<1e-10 and z['sse']<1e-23 and z['jmag']<1e-12
 def test_affine(self):
  z=estimate(toy('aff'));d=z[0]
  assert abs(d['beta']-1)<1e-10 and d['sse']<1e-23 and d['jmag']<1e-12
  assert abs(compare(z,z)['errC'])==0 and d['failed']==0
  assert estimate(toy('shared'))[0]==d
 def test_curve(self):
  assert estimate(toy('cur'))[0]['sse']>1e-8
  assert estimate(toy('spread'))[0]['jmag']>1e-4
  assert estimate(toy('cur')[:-2])[0]['jmag']>1e-5
 def test_empty(self):
  z=estimate([]);assert not any(z[0].values()) and not any(compare(z,z).values())
  d=estimate([(1,codes([0]*16),U)])[0]
  assert d['months']==d['failed']==1 and d['identified']==0
 def test_shift(self):
  d=toy('aff')
  for i,(_,a,r) in enumerate(d):a[8:10]=[(-1)**i*U,0]
  assert not estimate(d)[0]['divide']
  assert ratio(1.,8192.)==122070312 and ratio(3.,8192.)==366210938
 def test_time(self):
  self.assertRaises(AssertionError,check,[3],3)
  s=np.arange('2015-03-01','2015-03-14',dtype='datetime64[D]')
  X=np.zeros((13,17,25),int);Y=np.ones((13,17));F=np.ones((13,17,5))
  for i,(_,row,r) in enumerate(toy('aff')):X[i,0,:22]=row;Y[i,0]=r/U
  a=make(s,X,Y,F,Y>0,0)
  assert len(a)==12 and estimate(a)[0]['months']==1
  X[-1]=X[0];Y[-1]=8
  assert a==make(s[:12],X[:12],Y[:12],F[:12],Y[:12]>0,0)
  assert a==make(s,X,Y,F,Y>0,0)[:12]
if __name__=='__main__':unittest.main()



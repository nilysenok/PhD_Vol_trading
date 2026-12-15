from core750 import *
import unittest
class T(unittest.TestCase):
 def test_boundary(self):
  for k in (2,3,10**24,10**24+1):
   a=10**30;z=(2*k+1)*a
   self.assertEqual(Table([z-1,z,z+1],[2*a]*3).high(k,1),4+2*(k%2))
 def test_oracle(self):
  rng=np.random.default_rng(42)
  rows=[(j,*[int(t)*10**12 for t in rng.integers(1,1000,3)]) for j in range(90)]
  rows.extend([(90,0,3,5),(91,10**48,10**48+1,10**48-1)])
  for d,t in [(3,9),(33,29),(10**18,10**16),(10**16,10**23)]:
   sets=[set() for i in range(4)]
   for j,q,u,m in rows:
    for i,tag in enumerate([11*q>d,11*round(Fraction(q*d,u))>d,11*round(Fraction(q*t,m))>d,11*q>u]):
     if tag:sets[i].add(j)
   v=tally(rows,[d],[t],92)
   np.testing.assert_equal(v[0],[92,*map(len,sets),*(len(sets[a]^sets[b]) for a,b in pairs)])
  self.assertRaises(AssertionError,tally,rows,[1],[1],91)
 def test_swap(self):
  rows=[(j,3,100,10) if j%2 else (j,1,1,7) for j in range(22)]
  y=tally(rows,[22,-1],[12,0],22)
  np.testing.assert_equal(y[0,[1,2,5]],[11,11,22])
  z=summarize(y,np.array([True,False]));self.assertEqual(z['AD_equal'],1)
  self.assertEqual(combine([z,z])['AD_sum'],44)
  self.assertEqual(combine([z,z])['n'],22)
  np.testing.assert_equal(tally([],[1],[1],22),0)
 def test_median(self):
  m=np.full((3,17,2),-1)
  for j in range(3):m[j,:8+j]=np.arange(1,9+j)[:,None]
  np.testing.assert_equal(market(m),[[8,255,0],[9,511,10],[10,1023,11]])
 def test_prefix(self):
  d=np.arange('2014-01-01','2014-05-01',dtype='datetime64[D]');s=d[50:80]
  a=[(d,np.linspace(.1,1.,len(d))) for _ in NAMES]
  f=market(morning(a,s))
  for j in [0,5,29]:
   for ax in [[(t[t<s[j]],r[t<s[j]]) for t,r in a],[(t,np.where(t>=s[j],np.nan,r)) for t,r in a]]:
    np.testing.assert_equal(f[[j]],market(morning(ax,s[[j]])))
if __name__=='__main__':unittest.main()

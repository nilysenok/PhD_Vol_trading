from core792 import *
from itertools import product
import unittest
class Hull(unittest.TestCase):
 def test_gap(self):
  d=[{None:(4,1),2:(1,1)},{None:(5,-1),3:(2,-1)}]
  _,p=panel([(t,22) for t in d])
  self.assertEqual(p['I']['num'],9);self.assertEqual(p['S']['num'],36)
  self.assertLess(F(p['P']['num'],p['P']['den']),9)
  g=hull(add(a,b) for a,b in product(*(a.values() for a in d)))
  self.assertEqual(closest(g)[1],9)
  d[0][3]=(1,1);self.assertEqual(panel([(t,22) for t in d])[1]['S']['num'],9)
 def test_conflict(self):
  a,p=panel([({None:(j,0)},22) for j in [-1,2]])
  self.assertEqual(p['P']['personal'],2);self.assertEqual(p['P']['possible'],0)
  self.assertEqual(hull([(x,0) for x in [1,2,2,3]]),[(1,0),(3,0)])
  self.assertEqual(scatter([],[]),({None:zero},0))
  self.assertEqual(closest([zero])[1],0)
 def test_even(self):
  for i in range(-19,20):self.assertEqual(even(i,2),round(F(i,2)))
  rows=[(10**9+j,(-1)**j*j,.1*j,.3) for j in range(1,30)]
  for i,k in enumerate([1,2]):
   z=[F(t[i],k*(10**9+t[0])) for t in rows]
   self.assertEqual([x[i] for x in grad(rows)],[round(10**9*(a-sum(z)/len(z))*(1-F(y)/F(x))) for a,(_,_,y,x) in zip(z,rows)])
if __name__=='__main__':unittest.main()

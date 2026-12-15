from core793 import *
import unittest
class D(unittest.TestCase):
 def test_direct(self):
  ms=[({None:(1,0),0:(-2,1)},22),({None:(2,1),2:(1,1)},22),({None:(1,2),3:(2,-1)},22),({None:(-1,2),2:(1,2)},22)]
  for i,g in enumerate(nets(ms)):
   own=ms[:i]+ms[i+1:];b=[]
   for drop in [None,0,1,2]:
    for d in [None,0,2,3]:
     p=zero
     for j,(q,_) in enumerate(own):
      if j!=drop:p=add(p,q.get(d,q[None]))
     b.append(p)
   self.assertEqual(g['B'],hull(b))
   changed=ms.copy();changed[i]=({None:(-21,0),991:(1,1)},44)
   for k in 'LFB':self.assertEqual(g[k],list(nets(changed))[i][k])
 def test_sign(self):
  q={None:(-30,30),1:(-70,0)};g=hull(q.values())
  p,d=closest(g);self.assertLess(orient(p)[0],0)
  a,_=check(g,22,q,22,d);self.assertEqual(a['share_num'],a['share_den'])
  a,_=check([(30,0)],22,q,22,d);self.assertLess(a['r'],0)
  rows,u=donors([({None:(200,0)},22),({None:(40,0)},22),({None:(-20,0)},22)])
  self.assertEqual(rows[0]['B']['num'],0);self.assertGreater(rows[0]['L']['num'],0)
  self.assertEqual(donors([({None:zero},0)]*17)[1]['B']['nonzero'],0)
if __name__=='__main__':unittest.main()

from core735 import *
import unittest,pandas as pd
class T(unittest.TestCase):
 def test_round(self):
  assert [rnd(a,2) for a in range(-5,6)]==[-3,-2,-2,-1,-1,0,1,1,2,2,3]
  assert scaled(0,22)==-1000000 and scaled(3,22)==500000
  assert slope([3,5,7],[9,5,1],2)==-4000000
  assert slope([1]*3,[1,2,3]) is None
 def test_fiber(self):
  a=[1,1]+[0]*15;f=[1,0]+[0]*14+[1]
  assert joint(a,f)==dict(k=2,m=2,z=1,shift=2,lo=0,hi=2,excess=13)
  assert joint([1]*17,[1]*17)['lo']==17
 def test_hull(self):
  tri=[(0,0),(4,0),(0,4)]
  assert solve(0,[(-1,0)]+tri)==(1,2,3,20,-4,0,24,16)
  for t in [(2,1),(2,2),(4,0)]:
   r=solve(0,[t]+tri+[(3,0)])
   assert r[-2:]==(16,16) and r[:3]==(1,2,3)
  assert solve(0,[(1,1),(0,0),(1,0),(2,0)]) is None
 def test_invariance(self):
  p=[(5,11),(0,1),(0,8),(2,3),(4,7),(4,7)]
  for i in range(len(p)):
   a=solve(i,p);b=solve(i,[(8-2*y,9-3*x) for x,y in p])
   assert b==a[:3]+tuple(6*k for k in a[3:])
 def test_calendar(self):
  ds=pd.date_range('2014-01-01',periods=90)
  tab=pd.DataFrame([(n,t,1.e-12) for n in NAMES for t in ds],columns=['ticker','date','rv'])
  tab.loc[tab.date==ds[44],'rv']=3.e-12
  w=panel(tab)
  assert len(w)==45
  a,f,r,g=next(iter(w.values()))
  assert a[0]==500000 and f[0]==g[0]==0 and r[0]==-43478
  for i in (45,62,89):
   p=panel(tab[tab.date<=ds[i]])
   x=tab.copy();x.loc[x.date>ds[i],'rv']=1.
   assert list(p.items())==list(w.items())[:i-44]==list(panel(x).items())[:i-44]
  t=tab[~((tab.date==ds[61])&(tab.ticker==NAMES[0]))]
  assert len(panel(t))==len(w)-2
  t=tab.copy();t.loc[(t.date>=ds[23])&(t.date<=ds[44]),'rv']=0
  assert next(iter(panel(t)))[0]==str(ds[46].date())
  parts=list(report(w))
  assert len(parts[5][-1])==len(parts[6][-1])==22 and len(parts[8][-1])==43
if __name__=='__main__':unittest.main()

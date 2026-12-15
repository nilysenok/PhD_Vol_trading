from core716 import *
from test711 import K714
import unittest
class End(unittest.TestCase):
 def test_intervals(self):
  for t in range(32):
   for j in (0,1):
    exact={category(v,t) if j==0 else category(t,v) for v in range(t*4+10)}
    self.assertEqual(options(-1,t) if j==0 else options(t,-1),exact)
  self.assertEqual(options(-1,-1),{category(i,j) for i in range(11) for j in range(11)})
  assert len(options(0,-1))==2
  for x,y in product(range(7),repeat=2):
   a,b,c=category(x,y)
   assert [a,b,c//8,(c//4)%2,(c//2)%2,c%2]==[y>x,x>y,y>2*x,x>2*y,y>4*x,x>4*y]
 def test_states(self):
  z=masks([(0,1)]*8+[(1,0)]*8)
  assert z==2**63 and np.array([z],dtype='<u8').tobytes()==bytes(7)+bytes([128])
  assert expand(z)==[[8,0,0,2,2],[8,0,0,2,2],[8,1,1,1,1]]
  a=masks([(1,1)]*15+[(-1,-1)])
  assert expand(a)[2][0]==1 and expand(a)[1][0]==7
  assert expand(masks([(0,0)]*16))==[[1,0,0,0,0]]*3
  assert expand(masks([(-1,0),(0,-1)]+[(3,3)]*14))[2][0]==9
 def test_direct(self):
  rng=np.random.default_rng(42)
  for _ in range(60):
   q=rng.integers(0,7,(16,2));q[0,0]=q[1,1]=q[2,0]=-1
   a=masks(q);b=masks(q[:,::-1])
   z=set()
   for j in product(*[options(*row) for row in q[:3]]):
    y=list(j)+[category(*p) for p in q[3:]]
    H=any(c&8 for x,w,c in y) and any(c&4 for x,w,c in y)
    r=[sum(t[0] for t in y)>=8,sum(t[1] for t in y)>=8,any(c&2 for x,w,c in y),any(c&1 for x,w,c in y),H,H]
    z.add(sum(2**(5-i) for i,u in enumerate(r) if u))
   assert a==sum(1<<k for k in z)
   assert b==sum(1<<(((k&21)<<1)|((k&42)>>1)) for k in z)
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
   np.testing.assert_equal(present(ax,d[46:84]),present(change,d[46:84]))
   for frame in label_times(ax,d[45:90],d[90]):
    h,a,i,v,*rest=frame
    assert (v<d[90]).all()
    if h==1:assert ((i==NAMES.index('IRAO'))&(d[45:90][a]==BAD)).any()
if __name__=='__main__':unittest.main()

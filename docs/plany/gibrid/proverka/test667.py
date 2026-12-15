from test666 import Masks,Wait,unittest,product
from core667 import *
from fractions import Fraction as F
from math import comb
def exhaustive(rows,end):
 z=np.zeros((end,2,3))
 for cuts in product([0,1],repeat=end-1):
  start=0;mass=np.ones((2,3))
  for i,b in enumerate(cuts+(1,),1):
   if not b:continue
   n=i-start;a=rows[start:i]
   y=[]
   for col in a.T:
    k=sum(col==1);r=sum(col>=0)
    y.append(1/((r+1)*comb(r,k)))
   tail=F(22*23,(n+21)*(n+22))
   p=tail*(F(2,n+23) if i<end else 1)
   q=F(22,23)**(n-1)*(F(1,23) if i<end else 1)
   mass*=np.array([float(p),float(q)])[:,None]*np.array([y[0],y[1],y[2]*y[3]])
   start=i
  z[n-1]+=mass
 return z/z.sum(0)
class Environments(unittest.TestCase):
 def setUp(self):
  self.r=np.array([[1,0,1,-1],[0,-1,-1,0],[-1]*4,[1,1,-1,1],[0,-1,0,-1],[1,1,1,-1],[0,-1,-1,0]])
 def test_enum(self):
  tr=[]
  out=filterpath(self.r,trace=tr)
  for t,(post,d) in enumerate(tr,1):
   expected=exhaustive(self.r,t)
   np.testing.assert_allclose(np.exp(post),expected,atol=1.e-14)
   for j,h in enumerate(H):
    age=np.arange(1,t+1)
    w=survive(age,h+1)
    val=out[t-1,j].reshape(3,6)
    cov=np.sum(expected[:,0]*(w[:,None]-(w[:,None]*expected[:,0]).sum(0))*(d-val[:,2]),0)
    np.testing.assert_allclose(val[:,0]-val[:,5],cov,atol=1.e-14)
 def test_omit(self):
  for i in range(len(self.r)):
   y=self.r[:i+1].copy();y[-1]=-1
   np.testing.assert_allclose(filterpath(y)[-1,:,::6],filterpath(self.r)[i,:,1::6],atol=1.e-14)
  assert not filterpath(np.full((110,4),-1)).any()
 def test_telescoping(self):
  for a in range(1,65):
   for j in [0,2,6,23,44]:
    self.assertAlmostEqual(survive(a,j),np.prod([1-2/(23+t) for t in range(a,a+j)]))
 def test_age(self):
  x=np.tile(self.r,(8,1));y=x.copy();y[:-1]=[1,1,1,-1]
  assert abs(filterpath(x)[-1,2,0]-filterpath(y)[-1,2,0])>1.e-3
  y[:]=x;y[:,3]=-1
  assert abs(filterpath(x)[-1,2,12]-filterpath(y)[-1,2,12])>1.e-3
 def test_prefix(self):
  ds=np.datetime64('2014-12-01')+np.arange(180)
  rng=np.random.default_rng(16)
  df=pd.DataFrame(dict(ticker=np.repeat(NAMES,180),date=np.tile(ds,17),rv=rng.exponential(size=180*17)))
  df=df[~((df.ticker==NAMES[2])&(df.date==pd.Timestamp(ds[46])))]
  start=ds[120]
  a=fullpath(df,start)
  assert np.array_equal(a[2][45,2],a[2][46,2])
  assert not (a[2][50:73,NAMES.index('IRAO')]-a[2][49,NAMES.index('IRAO')]).any()
  df.loc[df.date>=pd.Timestamp(start),'rv']=999
  b=fullpath(df,ds[-1])
  for x,y in zip(a,b):np.testing.assert_array_equal(x,y[:120])
  cutpath(df,ds[85:120],b)
 def test_rules(self):
  assert RULES[5:]==[t+j for t in 'SVA' for j in 'RLEGUC']
  assert tuple(H)==(1,5,22)
if __name__=='__main__':unittest.main()

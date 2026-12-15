from test666 import Masks,Wait,unittest,product
from core668 import *
from fractions import Fraction as F
from math import comb,factorial
from scipy.integrate import quad
def exact(rows):
 t=len(rows)
 law=np.zeros((t,13))
 for cuts in product([0,1],repeat=t-1):
  prior=np.ones(13);start=0
  for end,b in enumerate(cuts+(1,),1):
   if not b:continue
   n=end-start;a=rows[start:end]
   evidence=[]
   for col in a[:,:6].T:
    k=sum(col==1);r=sum(col>=0)
    evidence.append(1/((r+1)*comb(r,k)))
   m=sum(a[:,1]>=0);z=sum(a[:,6])
   mark=factorial(1+m)/(1+z)**(2+m)
   two=[evidence[0]*evidence[1],evidence[0]*mark,np.prod(evidence[2:])]
   d=F(22*23,(n+21)*(n+22))*(F(2,n+23) if end<t else 1)
   g=F(22,23)**(n-1)*(F(1,23) if end<t else 1)
   prior*=np.array(two+evidence+[mark]+two)*np.array([float(d)]*10+[float(g)]*3)
   start=end
  law[n-1]+=prior
 return law/law.sum(0)
class Joint(unittest.TestCase):
 def setUp(self):
  self.r=np.array([[1,0,1,0,-1,-1,.1],[0,-1,-1,-1,0,-1,0],[-1]*6+[0],[1,1,-1,-1,1,1,7],[0,-1,0,-1,-1,-1,0],[1,1,1,1,-1,-1,3],[0,-1,-1,-1,0,-1,0]])
 def test_enum(self):
  tr=[]
  out=filterpath(self.r,trace=tr)
  for t,(post,d) in enumerate(tr,1):
   prob=exact(self.r[:t]);np.testing.assert_allclose(np.exp(post),prob,atol=1.e-14,rtol=0.)
   for i,h in enumerate(H):
    v=out[t-1,i].reshape(3,6)
    w=survive(np.arange(1,t+1),h+1)
    prior=np.array([.5]*6+[1.])
    marg=prior+(prob[:,3:10]*w[:,None]*(d-prior)).sum(0)
    for j,pairs in enumerate([[(0,1)],[(0,6)],[(4,5),(2,3)]]):
     z=w*prob[:,j];T=sum(z);z/=T
     cov=0;L=0
     for k,(a,b) in enumerate(pairs):
      u=d[:,a];r=d[:,b]
      cov+=(-1)**k*sum(z*(u-sum(u*z))*(r-sum(r*z)))
      L+=(-1)**k*(marg[a]*marg[b]-prior[a]*prior[b])
     self.assertAlmostEqual(v[j,0]-v[j,5],T*cov)
     self.assertAlmostEqual(v[j,1],L)
  assert abs(v[1,5]-v[1,1])>1.e-4
 def test_integral(self):
  for m,t in [(0,0),(4,1),(3,50)]:
   f=lambda z:np.exp(logdensity(m,t,z))
   self.assertAlmostEqual(quad(f,0,np.inf)[0],1)
   self.assertAlmostEqual(quad(lambda z:z*f(z),0,np.inf)[0],(1+t)/(1+m))
  assert logdensity(0,0,.01)>0
 def test_omit(self):
  assert not np.max(abs(filterpath(np.tile([-1]*6+[0],(50,1)))))>1.e-14
  y=self.r.copy();y[:,2:6]=-1
  assert np.max(abs(filterpath(y)[:,:,12:]))<1.e-14
  np.testing.assert_array_equal(filterpath(y)[:,:,:12],filterpath(self.r)[:,:,:12])
 def test_survival(self):
  for n in range(1,35):
   for j in [0,2,6,23,44]:
    self.assertAlmostEqual(survive(n,j),np.prod([1-2/(23+t) for t in range(n,n+j)]))
 def test_decomp(self):
  for q in range(100):
   for d in range(1,60):
    self.assertAlmostEqual(22*q/d,min(1,22*q/d)+max(0,(22*q-d)/d))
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

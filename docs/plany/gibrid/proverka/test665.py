from test664 import Wait,unittest,product
from core665 import *
class Renewal(unittest.TestCase):
 def setUp(self):
  p=np.arange(1,17).reshape(4,4)
  self.p=p/p.sum(1)[:,None]
 def test_paths(self):
  p=self.p
  for T in (1,2,4,5):
   a=np.zeros((4,T+1))
   for seq in product(range(4),repeat=T):
    for j in (2,3):
     v=(j,)+seq
     prob=np.prod([p[b,c] for b,c in zip(v,v[1:])])
     cut=next((k for k in range(1,T+1) if v[k-1]<2<=v[k]),T+1)
     if j==2:
      hit=next((k for k in range(1,T+1) if v[k]%2),None)
      if hit:
       a[1,hit]+=prob
       if hit<cut:a[0,hit]+=prob
     else:
      length=min(T,cut,next((k for k,c in enumerate(v) if not c%2),T))
      a[2,:length]+=prob
      a[3,:length]+=prob/length
   y=paths(p,T)
   np.testing.assert_allclose(a,np.stack([*y,kernel(y[-1])]),atol=1.e-14)
 def test_renew(self):
  p=self.p;ws=kernels(p,p)
  for h in [1,3]:
   H=h+1
   for x in range(4):
    total=np.zeros(4)
    for v in product(range(4),repeat=H):
     a=(x,)+v
     prob=np.prod([p[b,c] for b,c in zip(a,a[1:])])
     charge=0;live=False
     for k in range(1,H+1):
      if a[k-1]<2<=a[k]:charge=2 if a[k]==3 else 1
      elif charge==2 and a[k]%2==0:charge=0
      elif charge==1 and a[k]%2:
       charge=0;live=k==H
     total+=prob*np.array([live,charge==2,a[-2]<2 and a[-1]==3,a[-1]==3])
    z=values(p,p,ws,h)[x]
    np.testing.assert_allclose(total,z[[0,9,12,14]])
 def test_geo(self):
  p=np.eye(4);p[2]=[0,1,0,0]
  a,f,o=paths(p)
  assert a[1]==1 and o.sum()==44 and kernel(o)[43]==1/44
  p[3]=[1,0,0,0]
  assert kernel(paths(p)[2])[0]==1
  for q in (0.,.03,.5,.999,1.):
   x=np.r_[q**np.arange(44),0.]
   np.testing.assert_allclose(geo(x),x,atol=1.e-14)
 def test_gap(self):
  d=np.datetime64('2014-11-03')+np.arange(80)
  x=np.tile(np.arange(len(d))%4,(17,1)).T
  x[24]=-1
  a,b,p,s=est(x)
  assert (a.sum((1,2))==77).all() and (a[:,3,1]==0).all()
  df=pd.DataFrame({'ticker':np.repeat(NAMES,80),'date':np.tile(d,17),'rv':np.tile(1.+np.arange(80)%4,17)})
  alt=df[~((df.ticker==NAMES[0])&(df.date>=pd.Timestamp(d[52])))].copy()
  alt.loc[alt.date>=pd.Timestamp(d[52]),'rv']*=100
  z=block(df,d[38:52]);y=block(alt,d[38:52])
  for x,w in zip(z[:-2],y[:-2]):np.testing.assert_array_equal(x,w)
  for h in H:np.testing.assert_array_equal(z[-1][h],y[-1][h])
 def test_alias(self):
  a,b,p,s=est(np.empty((0,17),int))
  assert (p==.25).all()
  for h in H:
   x=values(self.p,self.p,kernels(self.p,b),h)
   assert np.array_equal(x[:,11],x[:,12])
   if h==1:assert np.array_equal(x[:,15],x[:,16])
  assert RULES[5:]==[t+j for t in 'SVA' for j in 'RLEGUC']
 def test_maturity(self):
  d=np.datetime64('2014-11-03')+np.arange(80)
  x=np.arange(len(d)*17*19).reshape(-1,17,19)
  for h in H:
   for j in range(3):
    for i,(sd,v,u,_) in enumerate(pairs_for([(d,np.ones(80))]*17,d,x,j,h)):
     np.testing.assert_array_equal(sd,d[:-h])
     np.testing.assert_array_equal(v,d[h:])
     np.testing.assert_array_equal(u,x[:-h,i,6*j:6*j+6])
if __name__=='__main__':unittest.main()

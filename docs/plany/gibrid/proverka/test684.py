from core684 import *
from test681 import toy,unittest
def remove(x,y,k,j):
 a=np.delete(x[:,j],k,0);b=np.delete(y[:,j],k,0)
 return np.einsum('ti,tj->ij',a,a),np.einsum('ti,t->i',a,b)
class Check(unittest.TestCase):
 def test_direct(self):
  rng=np.random.default_rng(684)
  x=rng.normal(size=(6,17,6));y=rng.normal(size=x.shape[:2])
  x[1,2]=0;y[1,2]=0
  y[2,5]=1000
  u={};cache=initial(x,y,u)
  S,V,A,B=paths(x,y,cache,u)
  L,b,_,_,c,beta=cache
  for k in range(len(x)):
   F,z=map(np.stack,zip(*(remove(x,y,k,i) for i in range(17))))
   d=np.linalg.solve(F.mean(0)+ID,z.mean(0))
   for i in range(17):
    alt=F.copy();alt[i]=L[i]-ID
    r=z.copy();r[i]=b[i]
    e=np.linalg.solve(alt.mean(0)+ID,r.mean(0))
    for arr,G,t,p in [(S,F[i]+ID,z[i],c),(V,L[i],b[i],e),(A,F[i]+ID,z[i],d),(B,L[i],b[i],d)]:
     np.testing.assert_allclose(arr[k,i],np.linalg.solve(G,t+22*p),atol=1.e-12)
  assert np.argmax(abs(S[:,5]-beta[5]).max(1))==2
  assert abs(B-V).max()>0
 def test_null(self):
  x=np.ones((4,17,6));y=np.zeros((4,17))
  q=list(summary({},x,y,initial(x,y,{}),{}))
  assert len(q)==51 and all(r[t+'flip']==-1 and r[t+'abs']==0 for r in q for t in 'SVA')
 def test_boundary(self):
  a=np.array([0.,5.,-1.,1.e-10,-1.e-10,2.])
  np.testing.assert_equal(flips(a,a-5,a+1),[-1,1,1,-1,-1,1])
 def test_cuts(self):
  raw=toy().drop(index=range(2000,3100,17))
  first=raw.date.unique()[235]
  cut=panel(raw[raw.date<first])
  alt=raw.copy();alt.loc[alt.date>=first,'rv']*=1.e6
  for h in H:
   _,x,y,v=design(cut,len(cut.d),h)
   assert (~x.any(-1)).any()
   for b in [raw,alt]:
    data,X,Y,V=design(panel(b),len(cut.d),h)
    for s,t in [(X,x),(Y,y),(V,v)]:np.testing.assert_equal(s,t)
   records=list(summary(dict(h=h),x,y,initial(x,y,{}),{}))
   assert len(records)==51 and all(0<=r['Aabs'] and r['dates']==len(v) for r in records)
if __name__=='__main__':unittest.main()

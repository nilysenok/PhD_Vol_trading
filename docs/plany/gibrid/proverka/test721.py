from run721 import *
import unittest
def triple(k,a,b):
 u=np.array([PHI**(i-1) for i in H])
 return np.exp(k[...,None]+a[...,None]*u+b[...,None]*u*u)
class Influence(unittest.TestCase):
 def test_inverse(self):
  rng=np.random.default_rng(42);u=rng.normal(size=(3,17,17))
  F=triple(*u);M=np.exp(rng.normal(size=(17,17,2)))
  f,s=shape(F,M)
  check(s[:,:,:3],u.transpose(1,2,0))
  g,t=shape(7*F,7*M)
  np.testing.assert_equal(f,g);check(s[:,:,1:],t[:,:,1:]);check(t[:,:,0],s[:,:,0]+np.log(7))
  for j in range(17):
   new=F.copy();new[:,j]=3
   _,w=shape(new,M)
   check(w[:,j,13],s[:,j,13])
 def test_single(self):
  F=np.ones((1,17,3));M=np.zeros((1,17,2))
  F[0,0]=[1,.9,.72]
  f,s=shape(F,M)
  assert not f[0,:,2].any() and not f[0,:,7].any() and not s[0,:,7:10].any()
  F[0,1]=[1,.9,1.3]
  f,s=shape(F,M)
  assert f[0,:,2].sum()==2 and not f[0,:,3].any()
  F[0,2]=[1,.9,.35]
  f,s=shape(F,M)
  assert f[0,:,3].sum()==3 and f[0,0,4]
  assert s[0,0,15]<0<s[0,0,16]
  F[:]=[1,.9,1.3]
  f,s=shape(F,M)
  assert f[0,:,3].all() and not f[0,:,4].any()
  check(s[:,:,17],0.)
 def test_sign(self):
  k=np.zeros((1,17));a=k.copy()
  a[0,1]=.9;a[0,2]=-.3
  f,s=shape(triple(k,a,k),np.ones((1,17,2)))
  assert s[0,0,10]>0 and s[0,0,11]<0<s[0,0,12] and s[0,0,13]==0
 def test_full(self):
  rng=np.random.default_rng(1)
  for year in (2016,2018):
   d=np.arange('2014-01-01',f'{year+1}-01-01',5,dtype='datetime64[D]')
   ax=[]
   for i in range(17):
    t=d if i else np.delete(d,[93])
    ax.append((t,rng.uniform(1e-7,1e-3,len(t))))
   data=[]
   for period in periods(year):
    start=np.datetime64(period.start_time,'D')
    s=d[(d>=start)&(d<=np.datetime64(period.end_time,'D'))]
    f=replay(ax,s,start,np.ones((2,17))*.1)
    u=s[len(s)//2];other=[(t,np.where(t>=u,1.,y)) for t,y in ax]
    g=replay(other,s,start,np.ones((2,17))*.1)
    np.testing.assert_equal(g[s<=u],f[s<=u]);np.testing.assert_equal(shape(g[s<=u],centres(other,s[s<=u]))[1],shape(f[s<=u],centres(ax,s[s<=u]))[1])
    np.testing.assert_equal(centres(other,s[s<=u]),centres(ax,s[s<=u]))
    data.append((str(period),s,f))
   out=summarize(ax,data,'synthetic')
   assert len(out['gate'])==3
   panel=out['panel']
   assert len(panel)==17*sum(len(now) for block,now,f in data)
if __name__=='__main__':unittest.main()

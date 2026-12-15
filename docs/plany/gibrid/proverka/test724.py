from run724 import *
import unittest
class Triple(unittest.TestCase):
 def test_shape(self):
  a=np.zeros((5,22));a[0,0]=1;a[1,-1]=-1;a[2,:2]=[4,5];a[3]=np.arange(22)
  j,v,w,s,r=triple(a)
  check(j,np.array([3/22,-3/22,j[2],0.,0.]))
  check(v[:2]+j[:2],[1.,-1.]);assert s[0,-1]==r[0,-1]==0
  b=triple(3*a+5)
  for orig,new in zip((j,v,3*w,s,r),b):check(orig,new)
  rng=np.random.default_rng(42)
  for values in [rng.uniform(size=(2,22)),a]:
   _,_,_,S,V=triple(values)
   for i in range(22):
    W,K,J,*_=raw(np.delete(np.sort(values),i,axis=1))
    direct=np.divide(K.sum(1),W.sum(1),out=np.zeros(len(values)),where=W.sum(1)>0)
    check(S[:,i],J.mean(1));check(V[:,i],direct-J.mean(1))
 def test_cals(self):
  rng=np.random.default_rng(13)
  for year in (2016,2018):
   dates=np.arange('2014-06-01',f'{year+1}-01-01',12,dtype='datetime64[D]')
   dates=np.unique(np.r_[dates,BAD]);ax=[]
   for i,name in enumerate(NAMES):
    d=np.delete(dates,[35,42]) if i==0 else dates
    y=rng.exponential(size=len(d));y[::7]=0
    if name=='IRAO':y[d==BAD]=np.nan
    ax.append((d,y))
   days=dates[dates>=np.datetime64('2015-01-01')]
   F=rng.uniform(.25,1.25,(len(days),17))
   for h in H:
    grid=input_grid(ax,days,F,h)
    U,R,M,mask,_=grid
    for j in [0,1,7]:
     other=np.arange(17)!=j
     for i in range(len(days)):
      donors=other&np.isfinite(R[i])
      assert mask[i,j]==sum(1<<int(t) for t in np.flatnonzero(donors))
      if donors.sum()>=12:assert M[i,j]==np.median(R[i,donors])
      else:assert np.isnan(M[i,j])
    data=windows(ax,days,F,h,days)
    ok,z,c=compute(data)
    mat=matrix(data,ok,z,c);assert mat.shape==(len(days),17,106)
    coverage('fake',ax,days,year,h,data,ok,z)
    for t in [0,len(days)//2,len(days)-1]:
     replaced=[(d,np.where((d>=days[t])&np.isfinite(y),123.,y)) for d,y in ax]
     mod=np.where(days[:,None]>=days[t],10.,F)
     for trunc in (windows(replaced,days,mod,h,days[[t]]),prefix(ax,days,F,h,days[[t]])):
      for l,r in zip(trunc,data):np.testing.assert_equal(l,r[[t]])
      np.testing.assert_allclose(matrix(trunc,*compute(trunc)),mat[[t]],atol=1.e-11,rtol=0.)
if __name__=='__main__':unittest.main()

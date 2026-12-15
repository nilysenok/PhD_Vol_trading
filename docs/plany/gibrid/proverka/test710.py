from pre710 import *
from test709 import K712,Slots,Tests,unittest
def slow(z):
 n=z.shape[1];ret=np.zeros((n,9));c=np.zeros((n,3),int)
 for i in range(n):
  for j in range(n):
   if i==j:continue
   mu=[];obs=[]
   for k in range(z.shape[2]):
    h=z[-23:-1,[i,j],k]
    h=h[np.isfinite(h).all(1)]
    cur=z[-1,[i,j],k]
    if len(h)>=2 and np.isfinite(cur).all():
     obs.append(cur);mu.append((h*h).mean(0))
   if len(mu)<3:continue
   c[i]+=(1,len(mu),1-c[i,2])
   for lag in (0,1):
    b=np.array(obs);b[:,1]=np.roll(b[:,1],lag)
    sq=b*b
    r=np.divide(sq-mu,sq+mu,out=np.zeros_like(b),where=sq+mu>0)
    x,y=r.T;p,q=np.maximum(r.T,0);a,d=np.maximum(-r.T,0)
    ret[i,lag::3]+=np.mean([(x-x.mean())*(y-y.mean()),np.sign(b).prod(1)*p*q,a*q-p*d],axis=1)
    if lag==0:ret[i,2::3]+=(x.mean()*y.mean(),(p*q).mean(),(a*q+p*d).mean())
  ret[i]/=max(c[i,0],1)
 return c,ret
class K713(unittest.TestCase):
 def test_pair(self):
  rng=np.random.default_rng(59)
  z=rng.integers(-2,3,(23,5,12)).astype(float);z[rng.random(z.shape)<.4]=np.nan
  z[:-1,0,:2]=np.nan;z[-2:,0,:2]=0
  z[-1,1,1]=np.nan;z[:,2,2]=0
  c,x,_=matched(z);a,b=slow(z)
  np.testing.assert_equal(c,a);np.testing.assert_allclose(x,b,atol=1.e-14)
  assert np.max(abs(x[:,1::3]-x[:,::3]))>.001
  np.testing.assert_allclose(matched(z[:,::-1])[1][::-1],x,atol=1.e-14)
  z[:,1]*=16
  np.testing.assert_equal(matched(z)[1],x)
 def test_sign(self):
  z=np.ones((23,2,4));z[-1]=[[2,2,0,1],[2,1,3,1]]
  a=matched(z)[1];z[-1,1]*=-1
  b=matched(z)[1];b[:,3:5]*=-1
  np.testing.assert_equal(a,b);assert a[0,3]>0 and a[0,6]>0
  z[-1,1,:2]=np.nan
  assert not matched(z)[0].any()
  assert not matched(z[:22])[0].any()
 def test_both(self):
  rng=np.random.default_rng(778)
  for y in (2016,2018):
   dates=np.arange('2014-02-01',f'{y+1}-01-01',3,dtype='datetime64[D]')
   z=rng.normal(size=(len(dates),17,6));z[dates==BAD]=np.nan
   idx=np.flatnonzero(dates>=np.datetime64('2015-01-01'))
   days=dates[idx];cal=[dates]*17
   c,w=features(z,idx,[0,len(idx)-1]);X=design710(c,w)
   z[idx[12]:]=np.nan
   np.testing.assert_equal(w[12],matched(z[:idx[12]])[1])
   xp=np.ones((len(idx),17))
   for period in periods(y):
    start=np.datetime64(period.start_time,'D')
    current=(days>=start)&(days<=np.datetime64(period.end_time,'D'))
    v=targets0(days,cal,start)
    ax=[(dates[dates<start],rng.random((dates<start).sum())) for _ in NAMES]
    for k,h in enumerate(H):
     mem=valid(X[current],days,ax,start,X,v[:,:,k],h,xp)
     solve0=solve(mem,start,{},[],[])
     F=predict(np.ones((current.sum(),17,5)),X[current],solve0,True)[1]
     if str(period)=='2015Q1':assert (F==1.).all()
if __name__=='__main__':unittest.main()

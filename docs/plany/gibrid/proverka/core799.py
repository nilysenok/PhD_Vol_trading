from core798 import *
from scipy.special import ndtr
H=(1,5,22)
def local(d,t,p):
 assert (np.diff(t)>np.timedelta64(0,'m')).all() and (p>0).all() and np.isfinite(p).all()
 td=t.astype('datetime64[D]');m=(t-td)/np.timedelta64(1,'m')
 j=np.flatnonzero((m[1:]>=610)&(m[1:]<=1100)&(m[1:]%10==0)&(np.diff(t)==np.timedelta64(10,'m')))+1
 j=j[td[j]!=BAD]
 day=d.searchsorted(td[j]);np.testing.assert_equal(d[day],td[j])
 q=np.rint(1.e10*np.log(p[j]/p[j-1]))
 assert abs(q).max(initial=0)<2**62/(22*50)
 np.testing.assert_equal(q==0,p[j]==p[j-1])
 u=np.zeros((len(d),2),'<i8')
 np.add.at(u[:,0],day,1);np.add.at(u[:,1],day,q.astype('<i8'))
 assert max(u[:,0],default=0)<=50
 return u
def query(s,d,x):
 idx=d.searchsorted(s);ok=idx>=22
 u=np.zeros((len(s),44),'<i8')
 u[ok]=x[idx[ok,None]-np.arange(22,0,-1)].transpose(0,2,1).reshape(ok.sum(),44)
 u[u[:,:22].min(1)==0]=0
 return u
def oldsign(s,d,bar,active):
 r=[F(float(b))/F(float(a)) if a and b else None for a,b in bar]
 v=np.zeros(len(s),int)
 for j in np.flatnonzero(active):
  k=d.searchsorted(s[j]);a=prod(r[k-22:k])
  v[j]=int(a>1)-int(a<1)
 return v
def decode(u):
 R=u[:,22:];live=np.any(R!=0,axis=1)
 P=R.cumsum(axis=1)
 t=P[:,::-1];high=np.maximum.accumulate(t,axis=1)[:,-2::-1];low=np.minimum.accumulate(t,axis=1)[:,-2::-1]
 signs=(P[:,:21]<low).astype(np.int64)-(P[:,:21]>high).astype(np.int64)
 Z=((signs+1)*(3**np.arange(21))).sum(1)
 L=abs(signs).sum(1)
 return live,Z,L,signs,(P[:,21,None]-P[:,:21]),np.sign(P[:,-1])
def kernel(h,z):
 return 2*(ndtr(-z/np.sqrt(h+1))-ndtr(-z/np.sqrt(h)))
def weights(h,z):
 return kernel(h,z)/kernel(h,np.sqrt(h*(h+1)*np.log1p(1/h)))
def cycle(a,w):
 shape=(-1,3,7)
 a=a.reshape(shape);w=w.reshape(shape)
 q=w-w.mean(2,keepdims=True)
 u=(a*q).mean((1,2));v=(np.roll(a,1,axis=2)*q).mean((1,2))
 assert (abs(u)<=.25+1e-14).all() and (abs(v)<=.25+1e-14).all()
 return u,v
def moments(h,a,dist,R):
 energy=[sum(v*v for v in x) for x in R.tolist()]
 assert all(x>0 for x in energy)
 w=weights(h,abs(dist)/np.sqrt(np.asarray(energy,float)[:,None]/22))
 assert ((w>=0)&(w<=1+1e-13)).all()
 near=(a&(w>=.5)).any(1)
 far=np.array([any(live and 22*d*d>=h*n for d,live in zip(z,mask)) for n,z,mask in zip(energy,dist.tolist(),a.tolist())],bool)
 u,v=cycle(a,w)
 return near,far,u,v
def stats(u,ref,side):
 live,Z,L,signs,dist,side2=decode(u)
 both=live&(ref[:,3]>0)
 data=dict(days=len(u),live=live.sum(),gaps=(live&(u[:,:22]<50).any(1)).sum(),both=both.sum(),code=(both&(Z!=ref[:,4])).sum(),length=(both&(L!=ref[:,5])).sum(),sign=(both&(side!=side2)).sum(),extra=(live&~both).sum())
 for h in H:
  near,far,a,b=moments(h,signs[live]!=0,dist[live],u[live,22:])
  m=dict(h=h,near=near.sum(),far=far.sum(),positive=(a>1.e-12).sum(),negative=(a< -1.e-12).sum(),changed=(abs(a-b)>1.e-12).sum(),U=a.sum(),D=b.sum(),absU=abs(a).sum(),absD=abs(b).sum())
  n=data['live']>=22;w=n and m['near']>0
  yield data,m,np.array([n,w,w and min(m[k] for k in ('positive','negative','changed'))>0],int)

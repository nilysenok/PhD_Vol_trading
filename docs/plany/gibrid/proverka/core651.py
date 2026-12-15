"""K654. Nominally balanced relative corrections, own K653 paths."""
from core650 import *
mean=lambda x:x.mean(-1,keepdims=True)
mx=lambda x:np.max(abs(x),axis=-1,keepdims=True)
rms=lambda x:np.sqrt(mean(x*x))
def orient(X,xp):
 assert (xp>0).all() and np.isfinite(xp).all()
 f=xp[:,None,:]/mean(xp)[:,None,:]
 a=f-mean(f)
 w=a/np.where(mx(a)>0,mx(a),1.)
 v=mean(a*w)
 x=X[:,:,[0,6,12]].transpose(0,2,1).copy(order='C')
 z=x-mean(x)
 ok=(X[:,0,18,None,None]>0)&(mx(a)>1e-12)&(v>1e-12)&(mx(z)>1e-12)
 den=mean(w*w)
 def proj(y):
  val=y-w*mean(w*y)/np.where(den>0,den,1.)
  return val
 y=proj(z)
 l=np.roll(x,-1,axis=-1)
 yl=proj(l-mean(l))
 ok &= (mx(y)>1.e-12)&(mx(yl)>1.e-12)
 def unit(t):return t/np.where(ok,mx(t),1.)*ok
 return f,w,v,ok,unit(y),unit(yl),unit(z)
def actions(data,theta):
 f,w,v,ok,u,l,c=data
 scale=v/8
 def retract(y,t):
  h=t[None,:,None]*y
  lo=np.zeros_like(h[:,:,:1]);hi=(ok&(t[None,:,None]!=0)).astype(float)
  for _ in range(64):
   mid=(lo+hi)*.5
   r=h+mid*w
   left=8*mid<mean(f*r*r/(1+scale*r))
   lo=np.where(left,mid,lo);hi=np.where(left,hi,mid)
  e=(lo+hi)/2
  r=h+e*w
  b=r*scale
  assert mx(8*e-mean(f*r*r/(1+b))).max()<=1.e-10
  assert abs(b).max()<=.25 and abs(mean(b)).max()<=1.e-10 and abs(mean(f/(1+b))-1).max()<=1.e-10
  return b,e
 R,e=retract(u,theta[:,0]);L,el=retract(l,theta[:,1])
 E=scale*u*theta[None,:,0,None]
 G=(1+E)*mean(f/(1+E))-1
 G=np.where((ok&(theta[None,:,0,None]!=0)),G,0.)
 U=E*rms(R)/np.where(rms(E)>0,rms(E),1.)
 C=scale*c*theta[None,:,2,None]
 assert abs(rms(U)-rms(R)).max()<=1.e-10 and abs(mean(f/(1+G))-1).max()<=1.e-10
 B=np.stack([R,L,E,G,U,C],axis=2)
 assert np.isfinite(B).all() and (1+B>0).all()
 return B,e,el
def setup(X,xp):
 data=orient(X,xp)
 F=np.zeros_like(X);F[:,:,18]=X[:,:,18]
 b=actions(data,np.ones((3,3)))[0]
 F[:,:,:18]=b.reshape(len(X),18,17).transpose(0,2,1)
 return F,data
def issue(path,data,theta):
 b,e,l=actions(data,theta)
 p=path[:,:,1,None]/(1+b.reshape(len(path),18,17).transpose(0,2,1))
 return np.concatenate([path,p],axis=2),b,e,l
def pack_rows(days,axes,h,X,data,xp=None,positive=False):
 f,w,v,ok,u,l,c=data
 XL=v*l/8
 sm=[];vm=[];im=[];r=[];where=[]
 for i,(ds,y) in enumerate(axes):
  ids=np.where((ds>=days[0])&(ds<=days[-1]))[0]
  start=ids[:-h];end=ids[h:]
  valid=y[end]>0 if positive else y[end]>=0
  start=start[valid];end=end[valid];a=days.searchsorted(ds[start])
  assert np.array_equal(days[a],ds[start]) and (start+h==end).all()
  sm.extend(ds[start]);vm.extend(ds[end]);im.extend([i]*len(a));where.extend(a)
  r.extend(y[end]/xp[a,i] if xp is not None else np.zeros(len(a)))
 g=np.array(where,int);i=np.array(im,int)
 values=np.concatenate((X[g,i,:18].reshape(len(i),3,6),XL.transpose(0,2,1)[g,i,:,None]),axis=2)
 typ='datetime64[D]'
 return (np.asarray(sm,dtype=typ),np.asarray(vm,dtype=typ),i,np.array(r),ok[g,:,0],values)
def select(mem,c,j):
 if mem:s,v,i,r,ok,b=map(np.concatenate,zip(*mem))
 else:
  z=np.array([],dtype='datetime64[D]')
  return z,z,np.array([],int),np.empty(0),np.empty((0,7))
 assert (s<v).all() and (v<c).all()
 use=ok[:,j]
 return s[use],v[use],i[use],r[use],b[use,j]
def variability(i,b):
 lo=np.full((17,7),np.inf);hi=-lo
 np.minimum.at(lo,i,b);np.maximum.at(hi,i,b)
 return hi-lo>1.e-12
def solve(x,r,w):
 def f(t):return 22*t+fsum(w*x*(r-1/(1+t*x)))
 a,b=-1.,1.
 if f(-1.)>=0:return -1.,0.
 if f(1.)<=0:return 1.,0.
 if f(0.)==0:return 0.,0.
 for _ in range(64):
  t=(a+b)/2
  if f(t)>=0:b=t
  else:a=t
 t=(a+b)/2;err=abs(f(t))
 assert err<=1.e-10*(1+fsum(w*abs(x*r)))
 return t,err
def train(mem,c):
 theta=np.zeros((3,3));details=[]
 for j in range(3):
  s,v,i,r,B=select(mem,c,j)
  ds,k,n=np.unique(s,return_counts=True,return_inverse=True)
  var=variability(i,B);active=var[:,[2,6,5]].all() and len(ds)>=22
  for l,col in enumerate([2,6,5]):
   t,err=solve(B[:,col],r,1./n[k]) if active else (0.,0.)
   theta[j,l]=t
   details.append(dict(signal='SVA'[j],mode='RLC'[l],theta=t,kkt=err,days=len(ds),last=str(v.max()) if len(v) else '',active=bool(active),n=len(s),varying=var[:,col].sum()))
 return theta,details

from core799 import decode,weights,cycle,ndtr,H,np
from core592 import base,NAMES
from core746 import label
signals='WHUDSR'
rules=['B','XP','T','P','OR']+[a+'_'+k for a in signals for k in 'BCX']
def features(z,h):
 live,_,_,sg,dist,_=decode(z)
 x=np.zeros((len(z),52))
 if not live.any():return x,live
 a=abs(sg[live]);delta=dist[live]
 n=z[live,:22];r=z[live,22:]
 E=np.array([sum(v*v for v in q) for q in r.tolist()],float)
 p=np.cumsum(r,axis=1)/np.sqrt(E)[:,None]
 d=abs(delta)/np.sqrt(E[:,None]/22)
 w=weights(h,d)
 e=np.where(delta!=0,2*ndtr(-d/np.sqrt(1+h))/(1+h),0.)
 f=np.zeros((len(a),52));f[:,0]=1.
 f[:,1:11]=np.stack([n.mean(1)/50,(n==50).mean(1),np.log(np.sqrt(E/22)*1.e-10),p[:,-1],abs(p[:,-1]),p.mean(1),(p*np.arange(-21,22,2)/21).mean(1),p[:,-1]-p.min(1),p.max(1)-p[:,-1],a.mean(1)],axis=1)
 U,D=cycle(a,w)
 f[:,46:50]=np.stack([w.mean(1),e.mean(1),4*U,4*D],axis=1)
 c=17;cov=np.zeros((len(a),2));other=cov.copy();inter=np.zeros(len(a))
 for j in range(3):
  rg=slice(7*j,7*(j+1))
  b=a[:,rg];v=w[:,rg];direction=np.sign(delta[:,rg])
  f[:,11+2*j]=b.mean(1);f[:,12+2*j]=v.mean(1)
  for k,side in enumerate([1,-1,0]):
   use=direction==side
   num=use.sum(1);sb=(use*b).sum(1);sw=(use*v).sum(1)
   f[:,c:c+3]=np.stack([num,sb,sw],axis=1)/21;c+=3
   mu=sw/np.maximum(num,1)
   inter+=sb*(mu-v.mean(1))/21
   if k==2:
    assert not np.any(sb) and not np.any(sw)
    continue
   cent=use*(v-mu[:,None])
   cov[:,k]+=(cent*b).sum(1)/21
   shifted=np.zeros_like(b)
   for step in range(1,8):
    hit=use&np.roll(use,step,axis=1)
    if step==1:left=use.copy()
    hit&=left;shifted[hit]=np.roll(b,step,axis=1)[hit];left&=~hit
   assert not left.any() and np.array_equal(shifted.sum(1),sb)
   other[:,k]+=(cent*shifted).sum(1)/21
 f[:,44]=4*cov.sum(1);f[:,45]=4*(U-cov.sum(1))
 np.testing.assert_allclose(f[:,45],4*inter,rtol=0,atol=2.e-15)
 f[:,50]=4*(cov[:,0]-cov[:,1]);f[:,51]=4*(other[:,0]-other[:,1])
 x[live]=f
 return x,live
def order(s):
 if not len(s) or s[0]==0:return 0
 u=s/s[0]
 if np.any((u>1.e-13)&(abs(u-1.e-10)<=1.e-12)):raise ArithmeticError('threshold')
 return int((u>1.e-10).sum())
def sat(y,s):
 return np.divide(y,4*s+abs(y),where=s>0,out=np.zeros_like(y))
def check(train,now):
 n=len(train);ok=n>=22;angles=[];table=[]
 old=np.zeros((n,6));new=np.zeros((len(now),6))
 for j,cols in enumerate([np.arange(11),np.arange(17),np.r_[0:11,17:46]]):
  X=train[:,cols];z=train[:,46+2*j:48+2*j]
  U,s,V=np.linalg.svd(X,full_matrices=False)
  rank=order(s)
  U=U[:,:rank]
  p=np.einsum('nk,nj->kj',U,z)
  coeff=np.einsum('kn,kj->nj',V[:rank],p/s[:rank,None])
  resid=z-np.einsum('nk,kj->nj',X,coeff)
  aux=z-np.einsum('nk,kj->nj',U,p)
  sig=np.sqrt((resid**2).mean(0)) if n else np.zeros(2)
  if n:assert np.max(abs(sig-np.sqrt((aux**2).mean(0))))<1.e-11
  good=bool(np.all(sig>1.e-7))
  for k in range(2):table.append(dict(rule=signals[2*j+k],rank=rank,sigma=sig[k]))
  y=sat(resid,sig)
  old[:,2*j:2*j+2]=y
  new[:,2*j:2*j+2]=sat(now[:,46+2*j:48+2*j]-np.einsum('nk,kj->nj',now[:,cols],coeff),sig)
  cos=abs((y[:,0]*y[:,1]).sum())/np.sqrt(np.prod((y*y).sum(0))) if good else 0.
  angles.append(cos);ok=ok and good and n-rank>=5 and cos<1-1.e-6
 return dict(n=n,ok=int(ok),**dict(zip(['cW','cU','cS'],angles))),table,old,new
def roots(x,rho):
 def g(t):return (x*(rho[:,None]-1/(1+t*x))).sum(0)+22*t
 l=np.full(6,-.5);r=-l
 gl=g(l);gr=g(r)
 for _ in range(64):
  t=(l+r)/2;left=g(t)<0
  l[left]=t[left];r[~left]=t[~left]
 return np.where(gl>=0,-.5,np.where(gr<=0,.5,(l+r)/2))

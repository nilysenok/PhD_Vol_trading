from core787 import *
rules='B XP T P OR K'.split()+[k+'_'+v for k in 'FPS' for v in 'ORDTAMHG']
def make(x,Y,t,B):
 n=len(t)
 live=np.zeros((n,17),bool);values=np.zeros((n,17,67))
 if min(t)<3:
  q=t>=3
  if q.any():live[q],values[q]=make(x,Y,t[q],B[q])
  return live,values
 a=x[t-1]
 alive=(a[:,:,0]==1)
 pool=alive&(x[t-2,:,0]==1)&(x[t-3,:,0]==1)
 donors=pool[:,None,:]&~np.eye(17,dtype=bool)
 count=donors.sum(2)
 live=alive&np.roll(alive,1,axis=1)&(count>=9)
 c=a[:,:,[1,2,*range(3,15),19,20,21,22,23,18]].astype(float)/U
 cols=[0,2,3,5,6,8,9,11,12]
 c[:,:,cols]=a[:,:,[1,3,4,6,7,9,10,12,13]]/50.
 assert (Y[t-1][alive]>0).all() and (B>0).all()
 p=np.where(alive,Y[t-1],0.)
 z=np.concatenate([(p/(p+B))[:,:,None],c],axis=2)
 weights=donors/np.maximum(count[:,:,None],1)
 avg=lambda u:np.einsum('tij,tjk->tik',weights,u)
 f,g,h=[x[t-j,:,24:27]/U for j in (1,2,3)]
 controls=np.concatenate([z,avg(z),count[:,:,None]/16,abs(f)],axis=2)
 assert controls.shape[2]==46
 add=np.stack([f,np.roll(f,1,axis=1),avg(f-g),avg(g-h),avg(abs(f)-abs(g)),avg(abs(f)),avg(abs(g))],axis=3)
 values=np.concatenate([controls,add.reshape(n,17,21)],axis=2)
 values[~live]=0.
 return live,values
def training(s,m):
 i,j=np.where(m)
 return s[i],j,1/m.sum(1)[i]
def scale(x,u):
 return np.clip(np.divide(x,u,out=np.zeros_like(x),where=u>1e-10),-3,3)
def stats(a,w):
 def mean(x):return np.einsum('i,ij->j',w,x)/w.sum()
 center=mean(a);r=a-center;raw=r[:,:46]
 sig=np.sqrt(mean(raw**2))
 C=np.column_stack([np.ones(len(w)),scale(raw,sig)])
 G=np.einsum('ij,ik,i->jk',C,C,w)+22*np.eye(47)
 cross=np.einsum('ij,ik,i->jk',C,r[:,46:],w)
 proj=np.linalg.solve(G,cross)
 u=r[:,46:]-np.einsum('ij,jk->ik',C,proj)
 sigma=np.sqrt(mean(u*u))
 return center,sig,C,G,proj,sigma,scale(u,sigma)
def root(x,w,r,k):
 def score(t):return np.sum(w*x*(r-1/(1+t*x)),axis=0)+22*(t-k)
 a=np.full(x.shape[1],-1/12);b=-a
 low=score(a)>=0;high=score(b)<=0
 for it in range(64):
  t=(a+b)*.5;u=score(t)
  a=np.where(u<=0,t,a);b=np.where(u>=0,t,b)
 return np.where(low,-1/12,np.where(high,1/12,(a+b)*.5))

from core720 import *
EPS=1e-10
marks='ready ready0 peer complete flip activeA activeB activeC'.split()
cols='k a b A H J U B B0 L R l r C III low high change'.split()
gram='A B C H J U B0 L R'.split()
indices=np.nonzero(~np.eye(17,dtype=bool))[1].reshape(17,16)
leave=np.nonzero(~np.eye(16,dtype=bool))[1].reshape(16,15)
def active(x):return np.abs(x)>EPS
def check(x,y):np.testing.assert_allclose(x,y,atol=1.e-11,rtol=0.)
def one_day(F,M):
 assert (F>0).all() and np.isfinite(F).all()
 u=np.array([PHI**(i-1) for i in H])
 f=np.log(F)
 d=(f[:,:,[0]]-f[:,:,1:])/(1-u[1:])
 b=(d[:,:,0]-d[:,:,1])/(u[1]-u[2])
 a=d[:,:,0]-(1+u[1])*b
 k=f[:,:,0]-a-b
 check(k[:,:,None]+a[:,:,None]*u+b[:,:,None]*u**2,f)
 A=np.tanh(a/2);G=np.tanh(b/2)
 ok=M>0;logs=np.log(M,where=ok,out=np.zeros_like(M))
 B,B0=np.moveaxis(np.where(ok,np.tanh((k[:,:,None]-logs)*.5),0.),2,0)
 known=ok.all(2);L=np.where(known,np.tanh((logs[:,:,0]-logs[:,:,1])*.5),0.)
 stable=known&(np.abs(B)<.99)&(np.abs(B0)<.99)
 check(2*(np.arctanh(B[stable])-np.arctanh(B0[stable])),(logs[:,:,1]-logs[:,:,0])[stable])
 pool=A[:,indices]
 R=pool.mean(2)
 l=(16*R-pool.max(2))/15;r=(16*R-pool.min(2))/15
 C=np.clip(0.,l,r)
 direct=pool[:,:,leave].mean(3)
 check(l,direct.min(2));check(r,direct.max(2));check(direct.mean(2),R)
 assert (np.abs(direct-R[:,:,None])<=.125+1e-11).all()
 assert (l<=R+1e-11).all() and (r>=R-1e-11).all() and (np.abs(C)<=np.abs(R)+1e-11).all()
 assert (C[active(C)]*R[active(C)]>0).all()
 short,middle,last=np.moveaxis(F,2,0)
 x=middle/short;y=last/short
 J=np.tanh((5.25*np.log(x)-np.log(y))/2);U=(middle-short)/(middle+short)
 w=x**5.25
 t=np.where(x<1,-x*np.expm1(4.25*np.log(x)),0.)
 z=np.where(x<1,y-w,0.)
 g=np.clip(last,short*w,middle)
 base=(g-last)/(g+last)
 def evaluate(i):
  T=t[:,i];Z=z[:,i]
  D=np.sum(T*T,axis=-1);N=np.sum(T*Z,axis=-1)
  valid=(D>1e-14)&(x<1)
  h=np.clip(np.divide(N,D,out=np.zeros_like(D),where=valid),0.,1.)
  v=short*(w+h*t)
  return valid,np.where(valid,(v-last)/(v+last)-base,0.)
 valid,Y=evaluate(indices)
 scenarios=[evaluate(indices[:,row]) for row in leave]
 full=valid&np.all([s[0] for s in scenarios],axis=0)
 alt=np.stack([s[1] for s in scenarios])
 lo=np.where(full,alt.min(0),0.)
 hi=np.where(full,alt.max(0),0.)
 change=np.where(full,np.max(abs(alt-Y),axis=0),0.)
 flip=full&(((Y>EPS)&(lo<=EPS))|((Y<-EPS)&(hi>=-EPS)))
 flags=np.stack([ok[:,:,0],ok[:,:,1],valid,full,flip,active(A),active(B),active(C)],axis=2).astype('i1')
 scores=np.stack([k,a,b,A,G,J,U,B,B0,L,R,l,r,C,Y,lo,hi,change],axis=2)
 assert np.isfinite(scores).all()
 return flags,scores
def shape(F,M):
 results=[one_day(np.ascontiguousarray(f[None]),np.ascontiguousarray(m[None])) for f,m in zip(F,M)]
 return tuple(np.concatenate(x,axis=0) for x in zip(*results))

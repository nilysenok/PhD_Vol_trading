from core592 import NAMES,H,PHI,step,forecast,BAD,np,log,fsum
import hashlib
def centres(ax,days):
 out=np.zeros((len(days),17,2))
 for j,(t,y) in enumerate(ax):
  q=np.where(np.isfinite(y)&(y>=0),np.rint(y*1.e12),-1).astype('i8')
  if len(q)<22:continue
  windows=np.sort(np.lib.stride_tricks.sliding_window_view(q,22),axis=1)
  dual=np.where(windows[:,0]<0,0,windows[:,10]+windows[:,11])/(2*10**12)
  for k in (0,1):
   rows=t.searchsorted(days)-22*(k+1)
   ok=rows>=0
   out[ok,j,k]=dual[rows[ok]]
 return out
def local(F,B):
 a,b,c=F.T
 sign=np.sign(a-B)
 s=sign*(a-B);t=sign*(b-B);u=sign*(c-B)
 ok=(B>0)&(s>0)&(t>=0)&(t<=s)
 sign=np.where(ok,sign,0.)
 low=t*np.power(np.divide(t,s,out=np.zeros_like(t),where=ok),4.25)
 def adjust(lo):
  g=B+sign*np.minimum(t,np.maximum(lo,u))
  assert (g[ok]>0).all()
  return np.where(ok,(g-c)/(g+c),0.)
 O=adjust(0)
 return sign,adjust(low)-O,O
def day(F,B,prev):
 F=np.asarray(F,float)
 assert F.shape==(17,3) and np.isfinite(F).all() and (F>0).all()
 a,b,c=F.T;x=b/a;y=c/a
 valid=a>=b;lx=np.log(x)
 L=b*np.exp(4.25*lx)
 I=np.where(valid,np.maximum(0,(L-c)/(L+c)),0)
 J=np.tanh(.5*(5.25*lx-np.log(y)));U=(b-a)/(a+b)
 np.testing.assert_allclose(I[valid],np.maximum(0,J[valid]),atol=1.e-12,rtol=0.)
 sig,II,O=local(F,B[:,0]);sig0,II0,_=local(F,B[:,1])
 w=x**5.25
 t=np.where(x<1,-x*np.expm1(4.25*lx),0)
 z=np.where(x<1,y-w,0)
 def peers(T,Z):
  j=np.nonzero(~np.eye(17,dtype=bool))[1].reshape(17,16)
  squares=T[j]**2
  D=squares.sum(1);N=(T[j]*Z[j]).sum(1)
  act=(x<1)&(D>1e-14)
  q=np.clip(np.divide(N,D,out=np.zeros_like(N),where=act),0.,1.)
  weights=np.divide(squares,D[:,None],out=np.zeros_like(squares),where=act[:,None])
  np.testing.assert_allclose(weights.sum(1),act.astype(float),atol=1.e-12,rtol=0.)
  effective=np.divide(1.,(weights*weights).sum(1),out=np.zeros_like(D),where=act)
  g=a*(w+q*t);g0=np.clip(c,a*w,b)
  assert (g[act]>0).all() and np.isfinite(effective).all()
  value=np.where(act,(g-c)/(g+c)-(g0-c)/(g0+c),0.)
  return act,value,act&((N<=0)|(N>=D)),weights.max(1),effective
 act,III,cap,peak,eff=peers(t,z)
 old,III0=peers(*prev)[:2]
 flags=np.column_stack([valid,sig,sig0,act,old,cap,B[:,0]>0,B[:,1]>0]).astype('i1')
 scores=np.column_stack([I,II,III,J,U,O,II0,III0,peak,eff])
 assert np.isfinite(scores).all()
 return flags,scores,(t,z)
def calc(F,B,prev):
 rows=[];values=[]
 for f,b in zip(F,B):
  flags,scores,prev=day(f,b,prev)
  rows.append(flags);values.append(scores)
 return np.stack(rows),np.stack(values),prev
def digest(a,dt):return hashlib.sha256(np.asarray(a,dtype=dt,order='C').tobytes()).hexdigest()
def empty():return np.zeros((2,17))

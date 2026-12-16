from core801 import *
from math import fsum
from core746 import label
fields='F D R RD A RA P Bgain Xgain absolute'.split()
def pressure(bank,h):
 M,d,*_=action(bank,h)
 p=d[:,:,0,0]
 B=bank[:,:,0];X=bank[:,:,1+H.index(h)]
 dist=abs(X-B)/M;z=abs(X-B)/(X+B)
 w=z*np.arctanh((2*dist)/(3+dist))
 mass=w.sum(1)
 mu=np.divide((w*z).sum(1),mass,out=np.zeros_like(mass),where=mass>0)
 good=(w>0)&(z!=mu[:,None])
 expect=np.sign(X-B)*np.sign(z-mu[:,None])
 np.testing.assert_equal(np.sign(p[good]),expect[good])
 assert not p[w==0].any()
 return p
def bound(B,X,y,p):
 assert min(B.min(),X.min(),y.min())>0
 l=np.minimum(B,X);M=np.maximum(B,X);tau=0.5/M
 assert (abs(p)<=tau).all()
 def opt(f):return np.clip((f-y)/(f*y),-tau,tau)
 def G(f,d):return np.log1p(f*d)-y*d
 dx=opt(X)
 u=y<l;v=y>M
 r=np.select([u,v],[opt(l),opt(M)],default=0.)
 F=G(X,dx);D=F*((X-B)*dx>=0);P=G(X,p)
 gb=G(B,r);gx=G(X,r)
 R=np.minimum(gb,gx)
 hit=(X-B)*r<0;miss=(p*r<=0)&(r!=0)
 RD=np.where(hit,0.,R);RA=R*(p*r>0);A=F*(p*dx>0)
 for a,b in [(F,R),(R,RD),(RD,0),(R,RA),(RA,0),(D,RD),(A,RA),(F,A),(A,P),(F,D),(D,0)]:
  assert (a-b>=-1.e-11*np.maximum(1,np.maximum(abs(a),np.abs(b)))).all()
 np.testing.assert_allclose((F-A)+(A-P),F-P,rtol=1e-12,atol=1e-12)
 np.testing.assert_equal(D[X==B],F[X==B])
 return dict(zip(fields,[F,D,R,RD,A,RA,P,gb,gx,abs(np.log1p(X*r)-np.log1p(B*r))]),low=u,high=v,rejected=hit,wrong=miss,cap=abs(dx)==tau)
def aggregate(q,w,sel):
 t=dict(n=sel.sum())
 for k,a in q.items():t[k]=fsum(w[sel]*a[sel]) if k in fields else a[sel].sum()
 b=t['Bgain'];x=t['Xgain']
 assert abs(min(b,x)-t['R']-.5*(t['absolute']-abs(x-b)))<=1e-11
 return t
def m17(y):
 ok=y>0
 assert ok.any(0).all()
 return ok,np.broadcast_to(1/(17*ok.sum(0)),y.shape)[ok]

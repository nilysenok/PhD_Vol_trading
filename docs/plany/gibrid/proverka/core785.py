from core592 import np,moments,PHI,H,NAMES
from core728 import prior
p=np.array([PHI**(h+1) for h in H])
eps=1.e-8
fields='R F Nold Nnew P J down up asym'.split()
labels='disc convex flip dominates interact gamma reverse large violation'.split()
def coeff(x):
 a,b,c=np.moveaxis(x,-1,0)
 u=(b-a)/(p[1]-p[0]);v=(c-b)/(p[2]-p[1]);q=(v-u)/(p[2]-p[0])
 return a-p[0]*(u-p[1]*q),u-(p[0]+p[1])*q,q
def predict(z,t=p):
 l,s,a,b,c,v=z
 return (l+a/2)[:,None]+(s+b)[:,None]*t+((c-v)/2)[:,None]*t*t
def pre(st,v,q):
 l,s,a,b,c=st
 return (l-q/2,s*PHI,a+q,b*PHI,c*PHI**2+(1-PHI**2)*v,v)
def renew(z,y):
 l,s,a,b,c,v=z
 V=a+2*b+c;u=l+s-v/2
 assert (V>=0).all()
 m,W=moments(u,V,y)
 d=m-u;g=W-V
 slope=np.divide(c+b,V,out=np.zeros_like(V),where=V>0)
 coef=np.where(V[:,None]>0,1+slope[:,None]*(p-1),0.)
 return coef*(d[:,None]+coef*g[:,None]*.5),d,g,(d*slope)**2,(V>0)&(y>=1.5*np.exp(u+V/2))
def good(y,ready,prev):
 return prev and ready.all() and (y>0).all()
def diagnose(left,right,za,zb,y,inside):
 a,b,c=coeff(left);t=PHI*p
 shifted=a[:,None]+t*(b[:,None]+c[:,None]*t)
 R=shifted-left;F=right-left
 A=predict(za);B=predict(zb)
 old=renew(za,y)[0]
 new,d,g,ref,large=renew(zb,y)
 down=renew(zb,y/2)[0]-new;up=renew(zb,y*2)[0]-new
 P=B-A;J=new-old
 for u in [A-shifted,F-R-P-new,F-R-old-(P+J),right-B-new]:
  assert np.max(abs(u))<=1.e-9
 a,b,c=coeff(F-R);disc=b*b-4*a*c
 if inside:
  assert max(abs(P).max(),abs(J).max())<=1.e-9
  assert (abs(disc-ref)<=eps*np.maximum(1.,abs(ref))).all()
 flip=(np.sign(F)!=np.sign(new))&(abs(F)>eps)&(abs(new)>eps)
 vals=[disc<-eps,c>eps,flip,abs(R)>abs(new)+eps,abs(J)>eps,g>eps,(up<-eps)|(down>eps),large,large&(d+g/2<=0)]
 count=np.stack([np.broadcast_to(z if z.ndim==2 else z[:,None],F.shape) for z in vals],2)
 tensor=np.stack([R,F,old,new,P,J,down,up,down+up],2)
 return count,np.concatenate([tensor*tensor,(R*new)[:,:,None]],2)

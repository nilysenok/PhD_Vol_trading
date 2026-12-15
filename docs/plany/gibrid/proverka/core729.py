from core728 import e,PHI,prior,H,NAMES,np,base
from fractions import Fraction
RULES='B XP T P OR L1 CA CD CW'.split()
CH='ADW'
FAM={k:'C'+k for k in CH}
def loading(a,b,c):
 assert np.isfinite(a+b+c).all() and (a>=0).all() and (c>=0).all()
 det=a*c-b*b
 for i in zip(*np.where(abs(det)<=1e-13*np.maximum(a*c,b*b))):
  x,y,z=map(Fraction.from_float,(float(a[i]),float(b[i]),float(c[i])))
  delta=x*z-y*y
  assert delta>=0
  det[i]=float(delta)
 assert np.min(det)>=0
 high=np.maximum(a,c)
 return np.sqrt(np.minimum(e,np.divide(det,high,out=np.zeros_like(det),where=high>0)))
def structure(d,ready,a,b,c,V,cc,p,orient=1):
 l=loading(a,b,c)*orient
 valid=ready&(l!=0)
 S=V+e
 n=S-l*l
 assert (n>=e-1.e-12).all()
 assert not (np.isnat(d)&ready).any()
 neighbor=(d[:,:,None]==d[:,None,:])&valid[:,None,:]&~np.eye(d.shape[1],dtype=bool)
 mass=np.sum(np.where(neighbor,(l*l/n)[:,None,:],0.),2)
 div=1+(n/S)*mass
 precision=mass/div
 coeff=l[:,:,None]*(np.array([1.,p,0.])-(cc/S)[:,:,None])
 count=neighbor.sum(2)
 active=(valid&(count>0))[:,:,None]&(abs(coeff)*np.sqrt(precision[:,:,None])>1.e-10)
 return l,S,n,neighbor,mass,div,precision,coeff,count,active
def geometry(data,h):
 xp,d,ready,V,r,C,(_,_,a,b,c,v)=data
 return structure(d,ready,a,b,c,V,C[:,:,H.index(h)],PHI**(h+1))
def joint(r,cc,ready,p,info):
 l,S,n,neighbor,mass,div,P0,b,count,active=info
 u=np.where(ready,r,0.)
 assert np.isfinite(u).all()
 mu=l*u/S
 score=np.sum(np.where(neighbor,(l*u/n)[:,None,:],0.),2)
 x=(score-mass*mu)/div
 adjust=np.where(ready[:,:,None],b*x[:,:,None]-.5*b*b*P0[:,:,None],0.)
 np.testing.assert_allclose(adjust[:,:,1],p*adjust[:,:,0]+(1-p)*adjust[:,:,2]+.5*p*(1-p)*l*l*P0*ready,rtol=0.,atol=1.e-10)
 assert (l*l*P0<=2*e+1.e-12).all()
 return adjust
def dense(r,d,cc,ready,p,info):
 l,S=info[:2]
 same=(d[:,:,None]==d[:,None,:])&ready[:,None,:]&ready[:,:,None]&~np.eye(d.shape[1],dtype=bool)
 off=np.where(same,l[:,None,:]*l[:,:,None],0.)
 diag=np.eye(d.shape[1])
 omega=off+S[:,:,None]*diag
 cov=off[:,None,:,:]*np.asarray([1.,p,0.])[None,:,None,None]+(cc[:,:,None]*diag)[:,None,:,:]
 inv=np.linalg.solve(omega,np.broadcast_to(diag,omega.shape))
 weights=np.einsum('bkij,bjm->bkim',cov,inv)
 x=np.where(ready,r,0.)
 val=np.einsum('bkij,bj->bik',weights,x)-.5*np.einsum('bkij,bkij->bik',weights,cov)
 return np.where(ready[:,:,None],val,0.)
def estimates(data,h,ref):
 xp,d,ready,V,r,C,(l,s,a,b,c,v)=data
 cc=C[:,:,H.index(h)]
 p=PHI**(h+1)
 R=r+e/2
 info=geometry(data,h)
 raw=joint(R,cc,ready,p,info)
 z=l+s*p+.5*(a+2*p*b+(c-v)*p*p)
 correction=(r+e/2-.5*cc)*cc/(V+e)
 base1=np.where(ready,np.exp(z+correction),ref)
 model=base1[:,:,None]*np.exp(raw)
 cross=np.where(ready[:,:,None],np.exp(z[:,:,None]+dense(R,d,cc,ready,p,info)),ref[:,:,None])
 assert np.isfinite(model).all() and (model>0).all()
 gap=np.max(abs(np.log(model)-np.log(cross)))
 assert gap<1.e-10
 return base1,model,raw,info,gap
def cost(info):
 P0,b=info[6:8]
 a=b[:,:,:,None];z=b[:,:,None,:];p=P0[:,:,None,None]
 err=np.expm1(z*(z-a)*p)+.5*(a*a-z*z)*p
 assert (err>=-1.e-12).all()
 return err

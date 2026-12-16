from core816 import np,hinge,menu
from math import fsum
lam=44-22/17
def concentration(h):
 u=fsum(h)
 return (u*u/fsum(h*h),max(h)/u) if u else (0.,0.)
def curvature(x,z,rho,gamma,mean):
 h=rho*x*x;t=rho*np.exp(-gamma*x)
 h0=fsum(h);h1=fsum(t*x*x)
 lhs=fsum(x*(t-1))
 assert abs(lhs-44*gamma+22*mean)<=1e-9*(1+abs(lhs))
 root=np.sqrt(rho)
 coef=np.linalg.lstsq(root[:,None]*z,root*x,rcond=1e-12)[0]
 u=np.einsum('ij,j->i',z,coef)
 e=x-u
 def score(y):return fsum((rho-1)*y)
 def energy(y):return fsum(rho*y*y)
 g=score(x);part=score(e);qe=energy(e)
 tol=1e-9*(1+abs(g)+h0)
 assert abs(g-score(u)-part)<=tol and abs(h0-energy(u)-qe)<=tol
 eff,share=concentration(h)
 return dict(rows=len(x),gamma=gamma,H0=h0,H1=h1,shrink0=lam/(lam+h0),shrink1=lam/(lam+h1),eff=eff,share=share,fresh=qe/h0 if h0 else 0.,score=g,part=part,direction=gamma*part,total=gamma*g),h,qe
def crossing(B,X,F,Q,y,old,new):
 H=hinge(B,X)
 np.testing.assert_equal(old,menu(B,X,F));np.testing.assert_equal(new,menu(B,X,Q))
 valid=y>0
 a=np.log1p((H-F)/F);b=np.log1p((Q-F)/F)
 eq=B==X;tie=~eq&(a==0);rest=~eq&~tie
 near=rest&(a*b>0)
 def count(q):return int((q&valid).sum())
 n=int(valid.sum())
 codes=[count(x) for x in [eq,tie,rest&(b==0),rest&(a*b<0),near]]
 assert sum(codes)==n
 ratio=a[valid&near]/b[valid&near]
 us=valid&(old!=new)
 toB=us&(B==new);toX=us&(X==new)
 assert np.array_equal(us,toB|toX)
 benefit=(y*(1/B-1/X)-np.log1p((X-B)/B))/(17*n)
 g=benefit[us]*np.where(toX[us],1,-1)
 return dict(n=n,**dict(zip(('equal','tie','still','away','toward'),codes)),first=ratio.min() if ratio.size else 0.,hit=int(sum(ratio<=1)),toB=count(toB),toX=count(toX),gainB=-fsum(benefit[toB]),gainX=fsum(benefit[toX]),positive=fsum(g[g>0]),harm=-fsum(g[g<0]))

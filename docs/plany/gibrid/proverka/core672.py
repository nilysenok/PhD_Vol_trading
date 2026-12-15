"""K675: level profile and backward expectation of a product of renewal rates."""
from core671 import *
RATES=np.exp2(-1/np.array([1.,5.,22.]))
def shift(u,v,w,prior):
 penalty=22
 rhs=np.array([fsum(w*(v-r*u)) for r in RATES])+penalty*prior
 den=fsum(w)+penalty
 a=np.maximum(0,rhs/den)
 assert np.all(np.where(a==0,rhs<=0,abs(den*a-rhs)<=1.e-12*(1+abs(rhs))))
 return a
def weight(d,prior):
 x=prior*np.exp(-22*(d-min(d)))
 assert np.all(x>0) and np.isfinite(x).all()
 x/=fsum(x)
 assert abs(x.sum()-1)<1.e-12 and min(x)>0
 return x
def rates(x,y,a,j):
 count=np.bincount(2*a+j,minlength=4).reshape(2,2)
 if count.min()<1:return SimpleNamespace(count=count,ok=False)
 P=(count+1)/(count.sum(1,keepdims=True)+2)
 assert np.all(P>0) and abs(P.sum(1)-1).max()<=1.e-12
 L=fsum(y)/len(y)
 u=x/L;v=y/L
 spread=np.ptp(u)
 if spread<=1.e-12:return SimpleNamespace(count=count,ok=False)
 w=(1+u)**-2
 W=fsum(w)
 A=shift(u,v,w,1-RATES)
 f=A+u[:,None]*RATES
 assert np.all(f>0) and np.all(v>0)
 q=v[:,None]/f
 e=q-1-np.log(q)
 losses=np.array([[fsum(col)/sum(mask) for col in e[mask].T] for mask in [np.ones(len(y),bool),j==0,j==1]])
 nu=weight(losses[0],np.ones(3))
 mass=np.stack([nu,weight(losses[1],nu),weight(losses[2],nu)])
 rho,r0,r1=np.einsum('ij,j->i',mass,RATES)
 offsets=np.stack([A]+[shift(u[j==k],v[j==k],w[j==k],A) for k in (0,1)])
 levels=L*np.einsum('ij,j->i',offsets,nu)/(1-rho)
 assert np.all(levels>0) and np.isfinite(levels).all()
 variance=fsum(nu*(RATES-rho)**2)
 return SimpleNamespace(count=count,ok=True,P=P,base=L,spread=spread,W=W,l=levels[0],L=levels[1:],rho=rho,r=np.array([r0,r1]),nu=nu,mass=mass,losses=losses,offsets=offsets,variance=variance,gaps=variance*(1-P.diagonal()))
def estimate_all(obs,c):
 return [rates(*sample(obs,c,k)) for k in range(17)]
def renewal(P,nu,h):
 # V(j,r) = expected product over remaining steps given state before multiplication
 V=np.ones((2,3))
 stay=P.diagonal()[:,None]
 for k in range(h):
  fresh=np.einsum('ij,j->i',V,nu)[::-1,None]
  V=RATES*(stay*V+(1-stay)*fresh)
 return np.einsum('ij,j->i',V,nu)
def coefficients(a,d,h):
 P=a.P;l=a.l;r=a.rho
 level=np.stack([a.L-l,(d.L/d.l)*l-l],axis=1)
 rat=np.stack([a.r,d.r],axis=1)
 S=np.zeros((2,2));V=np.ones((2,2));p=np.eye(2)
 for k in range(h):
  p=np.einsum('ij,jk->ik',p,P)
  S=r*S+(1-r)*np.einsum('ij,jk->ik',p,level)
  V=np.einsum('ij,jk->ik',P,rat*V)
 A=np.column_stack([renewal(P,a.nu,h),np.full(2,fsum(a.nu*RATES**h)),renewal(d.P,a.nu,h)])
 if h==2:assert np.max(abs(A[:,1]-A[:,0]-a.gaps))<1.e-12
 return S,V,A
def contrasts(X,N,J,a,d,h):
 H=h+1;r=a.rho;l=a.l
 S,V,A=coefficients(a,d,H)
 dr=r**H;dx=X-l
 D=l+dr*dx
 out=np.empty((len(X),3,6))
 assert (D>0).all() and (N>0).all() and (X>0).all()
 out[:,:,1:4]=np.log1p(np.stack([D-N,X-N,l-N],axis=1)/N[:,None])[:,None,:]
 zS=np.column_stack([S[J,0],(1-dr)*(a.L[J]-l),S[J,1]])
 zV=dx[:,None]*(np.column_stack([V[J,0],a.r[J]**H,V[J,1]])-dr)
 zA=dx[:,None]*(A[J]-dr)
 z=np.stack([zS,zV,zA],axis=1)
 assert (z>-D[:,None,None]).all()
 out[:,:,[0,4,5]]=np.log1p(z/D[:,None,None])
 assert np.isfinite(out).all()
 return out.reshape(len(X),18)
def issue(obs,days,params):
 before=obs.d.searchsorted(days)-1
 ok=(before>=0)[:,None]&obs.valid[before]
 M={h:np.zeros((len(days),17,19)) for h in H}
 if all(p.ok and p.count.min()>0 for p in params):
  for i,p in enumerate(params):
   rows=ok[:,i];idx=before[rows]
   for h in H:
    M[h][rows,i,:18]=contrasts(obs.q[idx,i],obs.N[idx,i],obs.j[idx,i],p,params[(i+1)%17],h)
    M[h][rows,i,18]=1
 return M

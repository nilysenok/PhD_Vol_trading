"""K674. Conditional first moment under switching attractors or decay."""
from run669 import *
from core664 import statuses
from math import fsum
from types import SimpleNamespace
def breadth(i):
 known=i>=0;up=i==1
 lo=up.sum(1,keepdims=True)-up
 hi=lo+16-(known.sum(1,keepdims=True)-known)
 return np.where(lo>=8,1,np.where(hi<8,0,-1))
def observations(raw,end):
 d,i=statuses(raw,end)
 j=breadth(i)
 q=np.zeros_like(i);N=np.zeros(i.shape)
 positions=[]
 for k,name in enumerate(NAMES):
  sub=raw[(raw.ticker==name)&(raw.date<pd.Timestamp(end))].sort_values('date')
  pos=d.searchsorted(sub.date.to_numpy('datetime64[D]'));positions.append(pos)
  p=np.rint(sub.rv.fillna(0).to_numpy()*1e12).astype(np.int64)
  q[pos,k]=p
  if len(pos)>22:
   N[pos[22:],k]=np.lib.stride_tricks.sliding_window_view(p[:-1],22).sum(1)/22
 valid=(i>=0)&(j>=0)&(q>0)
 assert np.all((q[valid]>N[valid])==i[valid])
 return SimpleNamespace(d=d,i=i,j=j,q=q,N=N,valid=valid,positions=positions)
def sample(obs,cut,k):
 pos=obs.positions[k]
 pos=pos[obs.d[pos]<cut]
 use=obs.valid[pos,k]
 mask=use[:-1]&use[1:]
 a=pos[:-1][mask];b=pos[1:][mask]
 return obs.q[a,k],obs.q[b,k],obs.j[a,k],obs.j[b,k]
def estimate(x,y,a,j):
 count=np.bincount(2*a+j,minlength=4).reshape(2,2)
 if count.min()<1:return SimpleNamespace(count=count)
 P=(count+1)/(count.sum(1,keepdims=True)+2)
 l=fsum(y)/len(y)
 w=((x-l)/(x+l))**2
 v=(x-l)*(y-l)/((x+l)**2)
 W=fsum(w);rho=np.clip((1+fsum(v))/(2+W),0,1)
 r=np.array([np.clip((22*rho+fsum(v[j==k]))/(22+fsum(w[j==k])),0,1) for k in (0,1)])
 L=np.array([(fsum(y[j==k])+22*l)/((j==k).sum()+22) for k in (0,1)])
 assert np.max(abs(P.sum(1)-1))<=1.e-14 and min(L)>0
 return SimpleNamespace(count=count,P=P,l=l,L=L,W=W,rho=rho,r=r,kappa=2+W)
def estimate_all(obs,c):
 return [estimate(*sample(obs,c,k)) for k in range(17)]
def power(r,k,h):
 return np.prod([(k*r+t)/(k+t) for t in range(h)])
def coefficients(a,d,h):
 # Backward dynamic programming. Each entry is conditional on the initial J.
 P=a.P;l=a.l;r=a.rho
 level=np.stack([a.L-l,(d.L/d.l)*l-l],axis=1)
 rates=np.stack([a.r,d.r],axis=1)
 S=np.zeros((2,2));V=np.ones((2,2));p=np.eye(2)
 for k in range(h):
  p=np.einsum("ij,jk->ik",p,P)
  S=r*S+(1-r)*np.einsum("ij,jk->ik",p,level)
  V=np.einsum('ij,jk->ik',P,rates*V)
 A=power(r,a.kappa,h)
 A0=power(r,a.kappa,h//2)*power(r,a.kappa,h-h//2)
 return S,V,np.array([A,A0,power(r,d.kappa,h)])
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
 zA=dx[:,None]*(A-dr)
 z=np.stack([zS,zV,zA],axis=1)
 assert (z>-D[:,None,None]).all()
 out[:,:,[0,4,5]]=np.log1p(z/D[:,None,None])
 assert np.isfinite(out).all()
 return out.reshape(len(X),18)
def issue(obs,days,params):
 before=obs.d.searchsorted(days)-1
 ok=(before>=0)[:,None]&obs.valid[before]
 M={h:np.zeros((len(days),17,19)) for h in H}
 if min(p.count.min() for p in params)>0:
  for i,p in enumerate(params):
   rows=ok[:,i];idx=before[rows]
   for h in H:
    M[h][rows,i,:18]=contrasts(obs.q[idx,i],obs.N[idx,i],obs.j[idx,i],p,params[(i+1)%17],h)
    M[h][rows,i,18]=1
 return M

"""K661. Explicit address matrices for 51 tasks and 3 controls."""
from core657 import features,weight,map15,K,rho,dots,ii,hh,same_i,same_h,np,fsum,axis,NAMES,H,gains
J=same_i.astype(float)-1/17
W=same_h.astype(float)-1/3
BASE={'S':J,'V':W,'A':J*W}
LOCAL={'S':J*same_h,'V':W*same_i,'A':J[17*hh+(ii+1)%17]*W}
M=['G','F']+[s+m for s in BASE for m in 'REKDL']
RULES=['B','XP','T','P','OR']+M
def center(e,p,v):
 mask=p>0
 assert not np.isnat(v[mask]).any()
 dates,j,n=np.unique(v[mask],return_inverse=True,return_counts=True)
 mass=np.bincount(j,weights=p[mask]).astype(float)
 avg=np.bincount(j,weights=(p*e)[mask])/mass
 single=n[j]==1
 avg[j[single]]=e[mask][single]
 ec=np.zeros_like(e)
 ec[mask]=e[mask]-avg[j]
 assert (ec[mask][single]==0).all()
 np.testing.assert_allclose(np.bincount(j,weights=(p*ec)[mask]),0,atol=2e-14)
 return ec,list(zip(dates,n,mass,avg))
def train(X,y,F,v):
 p,N,n=weight(y)
 e=np.where(p>0,y/F-1,0.)
 ec,byday=center(e,p,v)
 ok=bool(N>=22 and min(n)>0)
 mag,magc=[fsum((p*abs(z)).ravel()) for z in (e,ec)]
 t=1/(5*(1+22/N+max(mag,magc))) if ok else 0.
 x=map15(X,'R')
 raw,craw=[np.einsum('dt,dtj->tj',p*z,x) for z in [e,ec]]
 G={'G':np.tile(raw.sum(0),(51,1)),'F':np.einsum('ij,jk->ik',K,raw)}
 for s,A in BASE.items():
  g=np.einsum('ij,jk->ik',A,raw)
  G[s+'R']=g;G[s+'E']=np.einsum('ij,jk->ik',A,craw)
  G[s+'L']=np.einsum('ij,jk->ik',LOCAL[s],raw)
  G[s+'K']=g.copy();G[s+'K'][:,1:]=0
  G[s+'D']=g-G[s+'K']
 np.testing.assert_allclose(G['F'],6/17*G['G']+G['SR']/3+9/34*G['VR']+G['AR']/4,atol=2.e-15)
 proj={m:dots(G[m],x) for m in M}
 size={m:np.sqrt(np.sum(p*b*b)) for m,b in proj.items()}
 cos={}
 for s in BASE:
  for m in [s+k for k in 'REKDL']+['G','F']:
   a,b=proj[s+'R'],proj[m];den=size[s+'R']*size[m]
   cos[s,m]=np.sum(p*a*b)/den if den else 0.
 return dict(p=p,e=e,ec=ec,byday=byday,N=N,n=n,ok=ok,mag=mag,magc=magc,t=t,raw=raw,craw=craw,G=G,size=size,cos=cos,proj=proj)
def training(q):
 out={};p=q['p'];e=q['e'];ec=q['ec'];t=q['t']
 for s in BASE:
  for k in 'RE':
   m=s+k;proj=q['proj'][m];d=-t*proj
   norm=np.sum(q['G'][m]*(q['raw'] if k=='R' else q['craw']))
   price=fsum((p*rho(d)).ravel());linear=fsum((-p*d*e).ravel())
   gain=linear-price
   assert abs(norm-np.sum(p*proj*(e if k=='R' else ec)))<1.e-13
   if k=='R':assert gain+1.e-13>=t*(1-25*t/32)*norm
   else:assert abs(linear-t*norm-t*np.sum(p*(e-ec)*proj))<1.e-13
   assert abs(gain-np.sum(p*(np.log1p(d)-d*(1+e))))<1.e-13
   for tag,a in zip(['norm2','price','linear','gain'],[norm,price,linear,gain]):out[tag+m]=a
 return out
def issue(path,fit):
 x=map15(features(path),'R')
 z=np.stack([fit['t']*dots(fit['G'][m],x) for m in M],axis=0)
 assert (abs(z)<=.2).all()
 pred=np.concatenate([path,path[:,:,1:2]/(1.-z.transpose(1,2,0))],axis=2)
 for s in BASE:
  np.testing.assert_allclose(z[M.index(s+'R')],z[M.index(s+'D')]+z[M.index(s+'K')],atol=1.e-14)
 assert np.isfinite(pred).all() and (pred>0).all()
 return pred,z

from core730 import target,issue,svd,fsum,base,PHI,H,NAMES,np,optimize
from core732 import inquire
CH='DRZ'
FAM={k:k+'R' for k in CH}
RULES='B XP T P OR U DR DL DC RR RL RC ZR ZL ZC'.split()
def derive(cal,px,axes,days):
 d,codes,cnt,means,_=inquire(cal,px,[t for t,y in axes],days)
 y=[];ready=[]
 for i,(ds,r) in enumerate(axes):
  stop=ds.searchsorted(days)
  ix=np.flatnonzero(r[:stop[0]]>0)[:22]
  y.append(r[stop-1])
  ready.append(stop>ix[-1]+1 if len(ix)==22 else np.zeros(len(days),bool))
  assert np.array_equal(ds[stop-1],d[:,i])
 y=np.column_stack(y)
 rows=px[cal.searchsorted(d),np.arange(17)]
 delta=np.log(rows[:,:,1:]/rows[:,:,:-1])
 p=np.where(np.isfinite(delta),delta**2,0.)
 total=p.sum(2)
 a=(p*p).sum(2)/np.where(total>0,total,1.)**2
 m=cnt[:,:,2];q=cnt[:,:,3]/(2*np.maximum(m,1))
 ok=np.column_stack(ready)&(m>0)&np.isfinite(y)&(y>=0)
 assert (a<=1.+1.e-12).all() and (q<=1.).all()
 return (ok,d,m,a,q,y,means),codes
def features(m,z,plus,h):
 ok,d,num,a,q,y,means=m
 _,day,_,_,_,_,(l0,s0,p,b,c,v)=z
 assert np.array_equal(day,d)
 t=PHI**(h+1)
 before=np.exp(l0+s0*t+.5*(p+2*t*b+(c-v)*t*t))
 u=(plus-before)/(plus+before)
 v0=np.where(ok,y,1.)
 e=(v0-plus)/(v0+plus)
 N,n,l,R,raw,bg,neg,soft,Z,cross,same=np.moveaxis(means,-1,0)
 X=np.stack([u,e,abs(e),u*abs(e),a,num/40,q,n,l,bg,(cross+same)*.5,u*n,u*l,R,neg,Z,soft],axis=2)
 X[~ok]=0.
 assert np.isfinite(X).all()
 return X
def projection(mem):
 if not mem:
  return np.zeros((17,17)),np.zeros(17,int),np.zeros((17,10)),[dict(rule=rule,training_days=0,n=0,last='',theta=0.,rank=0,rms=0.,bound=0.,kkt=0.,identified=0) for rule in RULES[5:]]
 s,i,v,y,X=map(np.concatenate,zip(*mem))
 dates,ix,count=np.unique(s,return_counts=True,return_inverse=True)
 w=1/count[ix];root=np.sqrt(w)
 ns=np.bincount(i,minlength=17)
 means=np.zeros((17,17))
 for k in range(17):
  use=i==k
  if ns[k]:means[k]=np.average(X[use],axis=0,weights=w[use])
 x=X-means[i]
 pars=[];W=np.zeros((17,10))
 for j,rule in enumerate(RULES[5:]):
  idx=0 if rule=='U' else 11+2*CH.index(rule[0])+int(rule[1]=='L')
  direction=np.eye(17)[idx].copy()
  rank=0
  if rule[-1] in 'RL':
   p=11
   u,d,vt=svd(x[:,:p]*root[:,None],full_matrices=False,lapack_driver='gesvd')
   rank=int((d>d[0]*1.e-10).sum())
   coef=np.einsum('ji,j->i',vt[:rank],np.einsum('ij,i->j',u[:,:rank],root*x[:,idx])/d[:rank])
   direction[:p]-=coef
  r=np.einsum('ij,j->i',x,direction)
  rms=np.sqrt(fsum(w*r*r)/len(dates))
  enabled=rms>1.e-10 and len(dates)>=22
  theta=limit=error=0.
  if enabled:
   zn=r/rms
   if rank:assert np.max(abs(np.einsum('ij,i->j',x[:,:p],w*zn)))<1.e-7
   assert np.max(abs(np.bincount(i,weights=w*zn)))<1.e-7
   theta,limit,error=optimize(zn,w,y)
   W[:,j]=direction*theta/rms
  pars.append(dict(rule=rule,training_days=len(dates),n=len(y),last=str(v.max()),theta=theta,rank=rank,rms=rms,bound=limit,kkt=error,identified=int(enabled)))
 return means,ns,W,pars

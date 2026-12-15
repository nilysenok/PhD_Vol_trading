from core730 import target,issue,svd,fsum,base,PHI,H,NAMES,np,optimize
CH='HSD'
FAM={k:k+'R' for k in CH}
RULES='B XP T P OR U HR HL HC SR SL SC DR DL DC'.split()
def rotate(a):
 n=len(a)
 ix=np.arange(n)
 j=np.broadcast_to(ix,(n,n)).copy()
 mask=~np.eye(n,dtype=bool)
 j[mask]=np.roll(j[mask].reshape(n,n-1),1,axis=1).ravel()
 return a[j]
def panel(a,beta):
 n=len(a)
 b,l=(beta-beta.mean(0)).T
 q=b*b+l*l
 c=np.linalg.solve((n-2)*np.eye(n)+np.ones((n,n)),-q)
 assert abs(c.sum()+q.sum()/(2*(n-1)))<=1.e-12
 W=np.outer(b,b)+np.outer(l,l)-np.add.outer(c,c)
 np.fill_diagonal(W,0.)
 V=np.outer(l,b)-np.outer(b,l)
 assert all(abs(m.sum(j)).max()<=1.e-12 for m in (W,V) for j in (0,1))
 def calc(x):
  h=(x*b).mean(1)
  g=(x*l).mean(1)
  s=(x*W).mean(1)
  d=(x*V).mean(1)
  assert np.max(abs(s-(b*h+l*g-c*x.mean(1)-(x*c).mean(1)+(2*c-q)*a/n)))<=1.e-12
  assert np.max(abs(d-(l*h-b*g)))<=1.e-12
  return h,s,d
 H0,S,D=calc(np.broadcast_to(a,(n,n)))
 U,T,E=calc(rotate(a))
 assert abs(S.sum())<=1.e-12 and abs(D.sum())<=1.e-12
 return np.column_stack((a,np.full(n,n/17),np.broadcast_to(np.pad(np.sort(a),(17-n,0)),(n,17)),H0,U,S,T,D,E))
def derive(axes,days,beta,J):
 cal=np.unique(np.concatenate([d for d,_ in axes]))
 shape=(len(days),17)
 good=np.zeros(shape,bool);d=np.full(shape,np.datetime64('NaT','D'))
 coord=np.zeros(shape);y=np.zeros(shape)
 for i,(ds,r) in enumerate(axes):
  initial=np.flatnonzero(r[:ds.searchsorted(days[0])]>0)[:22]
  if len(initial)<22:continue
  for k,(j,t) in enumerate(zip(ds.searchsorted(days),cal.searchsorted(days))):
   if j<23 or j<=initial[-1]+1 or ds[j-1]!=cal[t-1]:continue
   w=r[j-23:j];jump=J[i][j-1]
   if not np.isfinite(w).all() or w.min()<0 or not np.isfinite(jump) or jump<0:continue
   B=fsum(w[:-1])/22
   if B<=0:continue
   coord[k,i]=jump/(jump+B)
   d[k,i]=ds[j-1];y[k,i]=w[-1];good[k,i]=True
 good[good.sum(1)<9]=False
 out=np.zeros(shape+(25,))
 for j,sel in enumerate(good):
  if sel.any():out[j,sel]=panel(coord[j,sel],beta[sel])
 size=np.broadcast_to(good.sum(1)[:,None],shape)
 code=(good*(1<<np.arange(17))).sum(1).astype('<u4')
 return (good,d,size,y,out),code
def features(m,z,plus,h):
 ok,d,num,y,avg=m
 _,day,_,_,_,_,(l0,s0,p,b,c,v)=z
 assert np.array_equal(day[ok],d[ok])
 t=PHI**(h+1)
 before=np.exp(l0+s0*t+.5*(p+2*t*b+(c-v)*t*t))
 u=(plus-before)/(plus+before)
 v0=np.where(ok,y,1.)
 e=(v0-plus)/(v0+plus)
 X=np.concatenate([u[:,:,None],e[:,:,None],avg],axis=2)
 X[~ok]=0.
 assert np.isfinite(X).all()
 return X
def projection(mem):
 if not mem:
  return np.zeros((17,27)),np.zeros(17,int),np.zeros((27,10)),[dict(rule=rule,training_days=0,n=0,last='',theta=0.,rank=0,rms=0.,bound=0.,kkt=0.,identified=0) for rule in RULES[5:]]
 s,i,v,y,X=map(np.concatenate,zip(*mem))
 dates,ix,count=np.unique(s,return_counts=True,return_inverse=True)
 w=1/count[ix];root=np.sqrt(w)
 ns=np.bincount(i,minlength=17)
 means=np.zeros((17,27))
 for k in range(17):
  use=i==k
  if ns[k]:means[k]=np.average(X[use],axis=0,weights=w[use])
 x=X-means[i]
 pars=[];W=np.zeros((27,10))
 for j,rule in enumerate(RULES[5:]):
  idx=0 if rule=='U' else 21+2*CH.index(rule[0])+int(rule[1]=='L')
  direction=np.eye(27)[idx].copy()
  rank=0
  if rule[-1] in 'RL':
   p=21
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

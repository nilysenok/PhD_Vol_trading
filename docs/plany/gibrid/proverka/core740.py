from core730 import target,issue,svd,fsum,base,PHI,H,NAMES,np,optimize
CH='PGN'
FAM={k:k+'R' for k in CH}
RULES='B XP T P OR U PR PL PC GR GL GC NR NL NC'.split()
def coords(a):
 top=a.max()
 lead=a==top
 return np.where(lead,top/lead.sum(),0.),np.where(lead,0.,np.sqrt(a))
def panel(a,f):
 n=len(a)
 X,V=coords(a);Y,W=coords(f)
 m=a.max()*f.max()
 def signal(x,v):
  common=fsum(x*Y)
  P=common-m/n
  G=fsum((v-v.mean())*(W-W.mean()))/n
  N=Y*(a.max()-x)
  assert abs(fsum(N)+common-m)<=1.e-12
  N-=N.mean()
  assert abs(fsum(N))<=1.e-12
  return np.full(n,P),np.full(n,G),N
 P,G,N=signal(X,V)
 L,B,D=signal(np.roll(X,1),np.roll(V,1))
 def ordered(x):return np.broadcast_to(np.pad(np.sort(x),(17-n,0)),(n,17))
 return np.column_stack((a,f,X,Y,np.full(n,n/17),np.full(n,m),ordered(a),ordered(f),P,L,G,B,N,D))
def amp(j,B):return np.rint(1.e6*j/(j+B))/1.e6
def derive(axes,days,J):
 cal=np.unique(np.concatenate([d for d,_ in axes]))
 shape=(len(days),17)
 good=np.zeros(shape,bool);d=np.full(shape,np.datetime64('NaT','D'))
 coord=np.zeros(shape+(2,));y=np.zeros(shape)
 for i,(ds,r) in enumerate(axes):
  initial=np.flatnonzero(r[:ds.searchsorted(days[0])]>0)[:22]
  if len(initial)<22:continue
  for k,(j,t) in enumerate(zip(ds.searchsorted(days),cal.searchsorted(days))):
   if j<24 or j<=initial[-1]+1 or not np.array_equal(ds[j-2:j],cal[t-2:t]):continue
   w=r[j-24:j];jump=J[i][j-2:j]
   if not np.isfinite(w).all() or w.min()<0 or not np.isfinite(jump).all() or jump.min()<0:continue
   B=fsum(w[:-2])/22
   if B<=0:continue
   coord[k,i]=amp(jump,B)
   d[k,i]=ds[j-1];y[k,i]=w[-1];good[k,i]=True
 good[good.sum(1)<9]=False
 out=np.zeros(shape+(46,))
 for j,sel in enumerate(good):
  if sel.any():out[j,sel]=panel(*coord[j,sel].T)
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
  return np.zeros((17,48)),np.zeros(17,int),np.zeros((48,10)),[dict(rule=rule,training_days=0,n=0,last='',theta=0.,rank=0,rms=0.,bound=0.,kkt=0.,identified=0) for rule in RULES[5:]]
 s,i,v,y,X=map(np.concatenate,zip(*mem))
 dates,ix,count=np.unique(s,return_counts=True,return_inverse=True)
 w=1/count[ix];root=np.sqrt(w)
 ns=np.bincount(i,minlength=17)
 means=np.zeros((17,48))
 for k in range(17):
  use=i==k
  if ns[k]:means[k]=np.average(X[use],axis=0,weights=w[use])
 x=X-means[i]
 pars=[];W=np.zeros((48,10))
 for j,rule in enumerate(RULES[5:]):
  idx=0 if rule=='U' else 42+2*CH.index(rule[0])+int(rule[1]=='L')
  direction=np.eye(48)[idx].copy()
  rank=0
  if rule[-1] in 'RL':
   p=42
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

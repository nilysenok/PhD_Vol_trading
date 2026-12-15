from core730 import target,issue,svd,fsum,base,PHI,H,NAMES,np,optimize
from core735 import scaled
CH='CBI'
FAM={k:k+'R' for k in CH}
RULES='B XP T P OR U CR CL CC BR BL BC IR IL IC'.split()
def panel(a,f,b):
 A=(a>0)*1.;F=(f>0)*1.
 K=A.mean();M=F.mean()
 P=(A-K)*(F-M);C=P.mean()
 L=(A-K)*(np.roll(F,1)-M);CL=L.mean()
 assert abs(C-(A*F).mean()+K*M)<1.e-14
 return np.column_stack(np.broadcast_arrays(a,f,abs(a),abs(f),A,F,K,M,K*M,C,CL,C*(b-b.mean()),C*(np.roll(b,1)-b.mean()),P-C,L-CL))
def derive(axes,days,beta):
 cal=np.unique(np.concatenate([d for d,_ in axes]))
 shape=(len(days),17)
 good=np.zeros(shape,bool);d=np.full(shape,np.datetime64('NaT','D'))
 coord=np.zeros(shape+(2,));y=np.zeros(shape)
 for i,(ds,r) in enumerate(axes):
  initial=np.flatnonzero(r[:ds.searchsorted(days[0])]>0)[:22]
  if len(initial)<22:continue
  for k,(j,t) in enumerate(zip(ds.searchsorted(days),cal.searchsorted(days))):
   if j<24 or j<=initial[-1]+1 or not np.array_equal(ds[j-2:j],cal[t-2:t]):continue
   w=r[j-24:j]
   if not np.isfinite(w).all() or w.min()<0:continue
   q=list(map(int,np.rint(w*1.e12)))
   c=sum(q[:22])
   if c<=0:continue
   coord[k,i]=[scaled(q[l],c)*1.e-6 for l in (-2,-1)]
   d[k,i]=ds[j-1];y[k,i]=w[-1];good[k,i]=True
 good[good.sum(1)<9]=False
 out=np.zeros(shape+(15,))
 for j,sel in enumerate(good):
  if sel.any():out[j,sel]=panel(*coord[j,sel].T,beta[sel])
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

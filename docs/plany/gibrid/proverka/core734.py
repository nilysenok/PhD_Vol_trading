from core730 import target,issue,svd,fsum,base,PHI,H,NAMES,np,optimize
from core732 import metrics,peer,sliding_window_view
CH='DPM'
FAM={k:k+'R' for k in CH}
RULES='B XP T P OR U DR DL DC PR PL PC MR ML MC'.split()
def contrast(n,l,t):
 # each (pairs,17,40,days,halves)
 def diff(a):return a[...,0]-a[...,1]
 x=diff(n);p=diff(l);j=diff(t)
 w=n.mean(-1)
 return np.stack((w[...,1],w[...,0],abs(x[...,1]),abs(x[...,0]),abs(j[...,1]),abs(j[...,0]),
                  .5*x.prod(-1),.5*p.prod(-1),.5*diff(x)*diff(j),.5*x.sum(-1)*j.sum(-1)),axis=-1)
def calc(px):
 # pairs,2,17,51
 both=sliding_window_view(np.isfinite(px).all(1),12,axis=-1).all(-1)
 take=both&(both.sum(1,keepdims=True)>=9)
 bits=(1<<np.arange(17,dtype=np.uint32))[None,:,None]
 codes=np.where(take,(both*bits).sum(1,dtype=np.uint32)[:,None,:]^bits,0).astype('<u4')
 r=np.log(px[:,:,:,1:]/px[:,:,:,:-1])
 a=sliding_window_view(r,11,axis=-1)[...,[0,1,3,4,6,7,9,10]].transpose(0,2,3,1,4).reshape(*both.shape,2,2,4)
 a=np.where(both[:,:,:,None,None,None],a,0.)
 assert np.isfinite(a).all()
 u,n,l,q=metrics(a)
 t=np.zeros_like(n)
 for i in range(17):
  w=np.arange(17)!=i
  v=a[:,w].transpose(0,2,3,4,1,5)
  count=both[:,w].sum(1)
  t[:,i]=peer(v,count[:,:,None,None])[0]
 values=contrast(n,l,t)
 num=take.sum(2)
 avg=np.where(take[:,:,:,None],values,0.).sum(2)/np.maximum(num[:,:,None],1)
 return codes,num,avg
def derive(cal,px,axes,days):
 pairs=[];y=[];ready=[]
 for i,(ds,r) in enumerate(axes):
  stop=ds.searchsorted(days)
  ix=np.flatnonzero(r[:stop[0]]>0)[:22]
  valid=(stop>ix[-1]+1) if len(ix)==22 else np.zeros(len(days),bool)
  s=np.maximum(stop[:,None]-np.array([2,1]),0)
  code=cal.searchsorted(ds[s]);code[stop<2]=-1
  pairs.append(code);y.append(r[s[:,1]])
  ready.append(valid)
 pairs=np.stack(pairs,axis=1)
 ix,rev=np.unique(pairs.reshape(-1,2),axis=0,return_inverse=True)
 rev=rev.reshape(pairs.shape[:2]);j=np.arange(17)
 vals=[calc(px[np.maximum(k,0)]) for k in np.array_split(ix,(len(ix)+23)//24)]
 codes,num,avg=[np.concatenate(z)[rev,j] for z in zip(*vals)]
 lost=pairs[:,:,0]<0
 codes[lost]=0;num[lost]=0;avg[lost]=0
 y=np.column_stack(y)
 d=cal[np.maximum(0,pairs[:,:,1])]
 ok=np.column_stack(ready)&(num>0)&np.isfinite(y)&(y>=0)
 assert (d[ok]<np.broadcast_to(days[:,None],ok.shape)[ok]).all()
 return (ok,d,num,y,avg),codes
def features(m,z,plus,h):
 ok,d,num,y,avg=m
 _,day,_,_,_,_,(l0,s0,p,b,c,v)=z
 assert np.array_equal(day[ok],d[ok])
 t=PHI**(h+1)
 before=np.exp(l0+s0*t+.5*(p+2*t*b+(c-v)*t*t))
 u=(plus-before)/(plus+before)
 v0=np.where(ok,y,1.)
 e=(v0-plus)/(v0+plus)
 a,b0,c0,d0,j,k,P,PL,M,ML=np.moveaxis(avg,-1,0)
 X=np.stack([u,e,abs(e),u*abs(e),num/40,a,b0,c0,d0,j,k,u*(a-b0),u*(a+b0),P,PL,M,ML],axis=2)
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

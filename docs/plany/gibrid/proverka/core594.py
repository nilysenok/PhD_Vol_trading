"""Own K597 variogram, two-channel proxies, Gamma and lognormal filters."""
from core592 import axis,forecast,base,pool,fit,PHI,R,LW,NAMES,K,H,DES
from scipy.special import wrightomega,polygamma
from scipy.optimize import brentq,nnls
import numpy as np
from math import log,fsum,pi

RULES=('XP','A','F','AQ','G','GG','GN','C','CM','CU','CN')
GROUPS=('XP','A','F','C','CM','CU','CN')
def proxies(ts,price):
 # Segment by time gaps and midnight, then take first longest run per date.
 dates=ts.astype('datetime64[D]')
 assert len(ts)==len(price) and (price>0).all() and np.isfinite(price).all()
 if not len(ts):return np.empty((0,2)),np.empty((0,2),int)
 assert (np.diff(ts)>np.timedelta64(0,'s')).all()
 cuts=np.r_[0,np.flatnonzero((dates[1:]!=dates[:-1])|(np.diff(ts)!=np.timedelta64(10,'m')))+1,len(ts)]
 size=np.diff(cuts);d=dates[cuts[:-1]]
 _,first,code=np.unique(d,return_index=True,return_inverse=True)
 length=np.maximum.reduceat(size,first)
 starts=cuts[:-1][np.flatnonzero(size==length[code])[np.r_[0,np.cumsum(np.add.reduceat((size==length[code]).astype(int),first))[:-1]]]]
 full=length//8
 bid=np.repeat(np.arange(len(full)),full)
 baseix=np.repeat(starts,full)+8*(np.arange(len(bid))-np.repeat(np.cumsum(full)-full,full))
 ix=baseix[:,None]+np.arange(0,8,2)
 r2=np.square(np.log(price[ix+1]/price[ix]))
 sums=np.zeros((len(full),2))
 np.add.at(sums,bid,np.stack((r2[:,0]+r2[:,3],r2[:,1]+r2[:,2]),axis=1))
 ok=(full>0)&(sums>0).all(1)
 out=np.full_like(sums,np.nan);out[ok]=np.log(sums[ok]/(2*full[ok,None]))
 return out,np.stack((starts,length),axis=1)

def trace(k,ends):
 # Lower triangle of pair distances via the two ordered diagonals at d and -d.
 n=len(ends)
 if n<2:return np.full(3,np.nan)
 mask=np.zeros(ends[-1]+1);mask[ends]=1
 d=np.arange(1,len(mask))
 cnt=np.correlate(mask,mask,'full')[len(mask):]
 off=np.array([np.maximum(0,k-d),2*PHI**d-PHI**np.abs(d-k)-PHI**(d+k),-1.*(d==k)])
 row=np.array([k,2*(1-PHI**k),2.])
 return row*(1-1/n)-2*np.sum(off*cnt,axis=1)/(n*n)

def mom(y,pr=None):
 ok=y>0
 if pr is not None:ok&=np.isfinite(pr).all(axis=1)
 ix=np.cumsum(np.r_[0,~ok])
 z=np.zeros_like(y);z[ok]=np.log(y[ok])
 records=[]
 for k in K:
  end=k+np.flatnonzero(ix[k+1:]==ix[:-k-1])
  n=len(end);m=0;free=0
  for e in end:
   if e>=free:m+=1;free=e+k+1
  row=trace(k,end);x=z[end]-z[end-k];rv=np.var(x) if n else np.nan
  rec=dict(n=n,m=m,d=rv,q=row[0],v=row[1],e=row[2])
  if pr is not None:
   a,b=(pr[end]-pr[end-k]).T
   if n:
    a=a-a.mean();b=b-b.mean()
    U=(a+b)*.5;W=(a-b)*.5
    da=np.mean(a*a);db=np.mean(b*b)
    du=np.mean(U*U);dw=np.mean(W*W);cov=np.mean(a*b)
    np.testing.assert_allclose([du-dw,du+dw],[cov,.5*(da+db)],rtol=2e-13,atol=1e-13)
   else:da=db=du=dw=cov=np.nan
   rec.update(da=da,db=db,du=du,dw=dw,cov=cov,ratio=dw/row[2])
  records.append(rec)
 return records

def design(rows):
 return np.array([[x[k] for k in 'qve'] for x in rows])
def rank(M):
 if not np.isfinite(M).all():return 0
 s=np.linalg.svd(M,compute_uv=False)
 return int((s>s[0]*1e-10).sum())
def solve(y,pr):
 a=mom(y);c=mom(y,pr)
 ok,x,xp=fit(y)
 assert all(r['n']==n and r['m']==m for r,(n,m,d) in zip(a,x))
 A=design(a);T=design(c)
 F=DES*np.array([1-1/max(r['n'],1) for r in a])[:,None]
 mats=dict(XP=DES,A=A,F=F,C=T[:,:2],CM=T,CU=T[:,:2],CN=T)
 ranks={k:rank(M) for k,M in mats.items()}
 avail=min(r['n'] for r in c)>=2 and ranks['C']==2 and ranks['CM']==3
 data=dict(XP=x[:,2],A=x[:,2],F=x[:,2],C=[r['cov'] for r in c],CM=[r['d'] for r in c],
           CU=[r['du'] for r in c],CN=[(r['da']+r['db'])/2 for r in c])
 result={}
 for label,M in mats.items():
  active=ok if label in ('XP','A','F') else avail
  npar=M.shape[1];rr=a if label in ('XP','A','F') else c
  counts=np.array([[r['n'],r['m'],d] for r,d in zip(rr,data[label])])
  if active:
   ans=nnls(M,np.asarray(data[label]))[0] if ranks[label]==npar else xp
  else:ans=np.zeros(npar)
  result[label]=(active,counts,ans)
 return result,a,c,ranks,mats

def shape(m,e):
 target=(m*e+pi**2/6)/(1+m)
 func=lambda x:float(polygamma(1,x))-target
 if not m:a=1.
 else:a=brentq(func,min(.5,.5/target),max(2.,2+2/target),xtol=1e-15,rtol=2e-15)
 assert abs(func(a))<=1e-11*(1+target)
 return a,target,func(a)

def combine(fits):
 if not any(row[0] for row in fits):
  return np.zeros((len(fits),3,len(fits[0][2]))),np.zeros(len(fits))
 return pool(fits)

def calibrate(axes,pr,c):
 fits=[solve(y[:d.searchsorted(c)],z[:d.searchsorted(c)]) for (d,y),z in zip(axes,pr)]
 stats={label:combine([r[0][label] for r in fits]) for label in GROUPS}
 param={label:s[0][:,2,:2].copy() for label,s in stats.items()}
 xp=param['XP']
 for i,rec in enumerate(fits):
  if not rec[0]['C'][0]:
   for k in ['C','CM','CU','CN']:param[k][i]=xp[i]
 param['AQ']=np.column_stack([xp[:,0],param['A'][:,1]])
 for label in ('G','GG','GN'):param[label]=xp
 q,v=np.stack([param[k] for k in RULES],axis=1).transpose(2,0,1)
 root=[]
 for i,rec in enumerate(fits):
  ok,x,_=rec[0]['XP']
  m=x[-1,1] if ok else 0
  root.append([shape(m,stats['XP'][0][i,j,2]) for j in (1,0)])
 return fits,stats,q,v,np.array(root)

def moments(a,V,y,alpha,e):
 # alpha=0 marks GN. Use centered log-likelihood relative to the mode.
 b=a.copy();C=V.copy()
 use=(V>0)&(y>0)&(alpha>0)
 zero=y==0
 b[zero]-=V[zero]*alpha[zero]
 if use.any():
  A=a[use,None];S=V[use,None];Y=y[use,None];p=alpha[use,None]
  w=wrightomega(np.log(Y)+np.log(S)+np.log(p)+p*S-A)
  u=A-p*S+w
  delta=np.sqrt(S/(1+w))*R
  logwt=LW-(w*(np.expm1(-delta)+delta)+.5*delta**2)/S
  mass=np.exp(logwt-logwt.max(axis=1,keepdims=True))
  mass/=mass.sum(1,keepdims=True)
  shift=(mass*delta).sum(1,keepdims=True)
  b[use]=(u+shift).ravel()
  C[use]=(mass*(delta-shift)**2).sum(1)
 gn=(V>0)&(y>0)&(alpha==0)
 if gn.any():
  E=e[gn];gain=V[gn]/(V[gn]+E)
  b[gn]+=gain*(np.log(y[gn])+.5*E-a[gn]);C[gn]=E*gain
 return b,C
def step(st,q,v,y,alpha,e):
 l,z,p,r,t=st
 l=l-.5*q;z=PHI*z;p=p+q;r=r*PHI;t=t*PHI**2+(1-PHI**2)*v
 a=l+z-.5*v;V=p+r+r+t
 assert np.min(V)>=-2e-12
 b,C=moments(a,np.maximum(V,0),y,alpha,e)
 k=np.where(V>0,(p+r)/np.where(V>0,V,1),0)
 j=np.where(V>0,(r+t)/np.where(V>0,V,1),0)
 diff=C-V
 st=np.array((l+k*(b-a),z+j*(b-a),p+k*k*diff,r+k*j*diff,t+j*j*diff))
 # Symmetry by construction. Check smaller eigenvalue at every step.
 assert np.isfinite(st).all() and np.min(st[2]+st[4]-np.hypot(st[2]-st[4],2*st[3]))>=-2e-12
 return st

def replay(axes,c,dates,cal):
 n=len(axes)
 ends=np.array([d.searchsorted(c) for d,y in axes])
 _,_,q,v,roots=cal
 alpha=np.ones_like(q);alpha[:,4:6]=roots[:,:,0];alpha[:,6]=0
 E=np.broadcast_to(roots[:,0,1,None],q.shape)
 st=np.zeros((5,*q.shape));st[2]=1/22;st[4]=v
 cold=np.ones(n,bool)
 histories=[];indices=[];baselines=[]
 for i,((d,y),end) in enumerate(zip(axes,ends)):
  ix=np.flatnonzero(y[:end]>0)[:22]
  stops=d.searchsorted(dates)
  baselines.append([base(y[:stop]) for stop in stops])
  if len(ix)<22:
   histories.append([]);indices.append(np.zeros(len(dates),int));continue
  cold[i]=False;st[0,i]=log(fsum(y[ix])/22)-1/44
  start=ix[-1]+1
  histories.append(y[start:stops[-1]]);indices.append(stops-start)
 B,t=np.array(baselines).transpose(2,1,0)
 ns=max(map(len,histories))
 states=np.empty((ns+1,*st.shape));states[0]=st
 hist=np.full((ns,n),np.nan)
 for i,y in enumerate(histories):hist[:len(y),i]=y
 for j,obs in enumerate(hist):
  st=step(st,q,v,np.broadcast_to(obs[:,None],q.shape),alpha,E)
  states[j+1]=st
 # Gather only own past indices. No forecast accesses padded steps.
 inp=states[np.array(indices).T,:,np.arange(n),:].transpose(2,0,1,3)
 out={h:np.concatenate((B[...,None],np.where(cold[:,None],B[...,None],forecast(inp,v,h))),axis=2) for h in H}
 assert all(np.isfinite(a).all() and (a>0).all() for a in out.values())
 return out,t.astype(int),inp[:,[0,-1]],cold

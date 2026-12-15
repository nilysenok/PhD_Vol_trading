"""K631, three horizons on the exact same historical rows."""
from core627 import *
RULES='B XP T P OR'.split()+[s+l for s in 'VJD' for l in 'RCGMS']
def dot(a,b):
 assert len(a)==len(b)
 return sum(t*u for t,u in zip(a,b))
def combine(P,w):return tuple(dot(v,w) for v in zip(*P))
def certificate(P,w):
 assert sum(w)==1 and min(w)>=0
 a=combine(P,w)
 assert min(dot(p,a) for p in P)==dot(a,a)
 return a
def hull(P):
 # In the affine plane, the minimizer is either interior or on an edge.
 assert len(P)==3
 def sub(x,y):return tuple(t-u for t,u in zip(x,y))
 origin=P[2];x=sub(P[0],origin);y=sub(P[1],origin)
 xx,yy,xy=dot(x,x),dot(y,y),dot(x,y)
 det=xx*yy-xy**2
 assert det>=0
 if det:
  a,b=-dot(x,origin),-dot(y,origin)
  i=Q(yy*a-xy*b)/det
  j=Q(xx*b-xy*a)/det
  w=(i,j,1-i-j)
  if min(w)>=0:return certificate(P,w),w
 candidates=[]
 for i,j in [(0,1),(0,2),(1,2)]:
  v=sub(P[j],P[i]);z=dot(v,v)
  fraction=min(1,max(0,-Q(dot(P[i],v))/z)) if z else 0
  w=[Q(0)]*3;w[i]=1-fraction;w[j]=fraction
  p=combine(P,w)
  candidates.append((dot(p,p),w))
 w=min(candidates,key=lambda t:t[0])[1]
 return certificate(P,w),w
def expand(P):
 return [(m,*(l if i==j else Q(0) for i in range(3))) for j,(m,l) in enumerate(P)]
def labels(axes,days,X,path):
 vals=[]
 rolled=np.roll(X,-1,axis=1)
 for i,(ds,y) in enumerate(axes):
  idx=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))[:-22]
  s=ds[idx];u=days.searchsorted(s)
  fut=idx[:,None]+np.array(H)
  assert (ds[fut]<=(days[-1])).all()
  R=y[fut]/np.column_stack([path[h][u,i,1] for h in H])
  ok=(X[u,i,0]==1)&np.isfinite(R).all(1)&(R>=0).all(1)
  vals.append((s[ok],ds[fut[ok]],X[u[ok],i],rolled[u[ok],i],R[ok]))
 return tuple(map(np.concatenate,zip(*vals)))
def step(a,X,R,w,mode,active):
 d=math.hypot(*map(float,a))
 m=R.shape[1]
 if d==0. or not active:
  assert not active or not any(a)
  return d,0.,0.,np.zeros((m,2)),np.zeros(m)
 vec=-np.array(a,float)/d
 personal=vec[1:] if len(vec)==4 else np.repeat(vec[1],m)
 u=np.column_stack([np.full(m,vec[0]),personal])
 z=X[:,[0]]*u[:,0]+X[:,[1]]*u[:,1]
 assert np.max(abs(z))<=1.+1e-14
 energy=np.array([fsum(w*t*t) for t in z.T])
 A=energy.mean() if mode=='M' else max(energy)
 t=min(.5,d/(22+4*A))
 coeff=t*u
 tx=X[:,[0]]*coeff[:,0]+X[:,[1]]*coeff[:,1]
 delta=np.array([fsum(w*(r*b-np.log1p(b))) for r,b in zip(R.T,tx.T)])
 bound=-t*d+2*A*t*t
 assert (delta.mean() if mode=='M' else max(delta))<=bound+1e-9
 assert bound+11*t*t<=1.e-9
 assert np.isfinite(delta).all() and np.isfinite(coeff).all()
 return d,A,t,coeff,delta
def solve(mem,c,key,params,certs):
 if mem:s,v,x,fake,R=map(np.concatenate,zip(*mem))
 else:s=np.array([],dtype='datetime64[D]');v=s.reshape(0,1);x=fake=np.empty((0,7));R=np.empty((0,3))
 assert (s[:,None]<v).all() and (v<c).all() and np.isfinite(R).all() and (R>=0).all()
 days,j,n=np.unique(s,return_counts=True,return_inverse=True)
 w=1/n[j];N=len(days);beta={h:{} for h in H}
 assert (x[:,1::2]==fake[:,1::2]).all()
 for k,label in enumerate('VJD'):
  t=1+2*k
  X=x[:,t:t+2];wrong=fake[:,t:t+2]
  base=exact(X,R,n[j]);full=expand(base)
  for mode in 'RCGMS':
   rule=label+mode
   use=wrong if mode=='C' else X
   if mode in 'RCG':
    P={'R':full,'G':base}.get(mode)
    if mode=='C':P=expand(exact(wrong,R,n[j]))
    a,mix=hull(P)
    rec=dict(**key,rule=rule,dim=len(a))
    for j0,p in enumerate(P):
     rec['w'+str(j0)]=str(mix[j0])
     for k0,q in enumerate(p):rec['g'+str(j0)+str(k0)]=str(q)
    for k0,q in enumerate(a):rec['a'+str(k0)]=str(q)
    rec['squared']=str(dot(a,a))
    certs.append(rec)
   if mode=='M':a=combine(full,[Q(1,3)]*3)
   if mode!='S':d,A,b,coef,delta=step(a,use,R,w,mode,N>=22)
   for i,h in enumerate(H):
    if mode=='S':d,A,b,coef,delta=step(base[i],use,R[:,[i]],w,mode,N>=22)
    idx=0 if mode=='S' else i
    rr=coef[idx]
    beta[h][rule]=rr
    params.append(dict(**key,h=h,rule=rule,N=N,last=str(v.max()) if len(v) else '',d=d,A=A,t=b,t0=rr[0],t1=rr[1],delta=delta[idx]))
 return beta
def predict(path,X,beta):
 series=[]
 for r in RULES[5:]:
  k='VJD'.index(r[0])*2+1
  q=X[:,:,k:k+2]
  if r[1]=='C':q=np.roll(q,-1,axis=1)
  t=beta[r]
  den=1.+(q[:,:,0]*t[0]+q[:,:,1]*t[1])
  assert den.min()>=.5-1.e-14 and den.max()<=1.5+1.e-14
  series.append(path[:,:,1]/den)
 F=np.concatenate([path,np.stack(series,axis=-1)],axis=-1)
 assert F.shape[-1]==20 and np.isfinite(F).all() and (F>0).all()
 return F

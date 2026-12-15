"""K630. Independent exact hull over the three archived predictions."""
from core624 import *
from fractions import Fraction as Q
import math
RULES='B XP T P OR'.split()+[s+l for s in 'VJD' for l in 'RTOMC']
REF={'R':1,'T':2,'O':4,'M':1,'C':1}
def signals(data,days):
 d,_,ok,U,J=data
 u=d.searchsorted(days)-1;e=u-1
 good=ok&((J>=0)&(J<=1)).all(1)
 active=(e>=0)&good[u]&good[e]
 a=u[active];b=e[active]
 out=np.zeros((len(days),17,7));out[active,:,0]=1.
 reverse=np.where(U[a]*U[b]<0,np.minimum(abs(U[a]),abs(U[b])),0.)
 for j,raw in enumerate((U[a]*(1-J[a]),J[a]-J[b],reverse)):
  m=raw.mean(1,keepdims=True)
  out[active,:,1+2*j]=m/math.sqrt(2)
  out[active,:,2+2*j]=(raw-m)/(2*math.sqrt(2))
 assert np.isfinite(out).all() and (np.sum(out[:,:,1:].reshape(-1,2)**2,axis=1)<=1.).all()
 return out,d[u],d[e]
def dot(x,y):return x[0]*y[0]+x[1]*y[1]
def area(x,y):return x[0]*y[1]-x[1]*y[0]
def combine(P,w):return tuple(sum(wi*pi[k] for pi,wi in zip(P,w)) for k in (0,1))
def certificate(P,w):
 assert sum(w)==1 and min(w)>=0
 a=combine(P,w)
 assert all(dot(p,a)>=dot(a,a) for p in P)
 return a
def hull(P):
 assert len(P)==3
 edges=[];areas=[]
 for i in range(3):
  j=(i+1)%3;k=(i+2)%3
  p,q=P[j],P[k];areas.append(area(p,q))
  v=(q[0]-p[0],q[1]-p[1]);den=dot(v,v)
  t=max(Q(0),min(Q(1),-Q(dot(p,v))/den)) if den else Q(0)
  w=[Q(0)]*3;w[j]=1-t;w[k]=t
  a=combine(P,w);edges.append((dot(a,a),w))
 S=sum(areas)
 if S and all(c*S>=0 for c in areas):w=[Q(c)/S for c in areas]
 else:w=min(edges,key=lambda z:z[0])[1]
 return certificate(P,w),w
def dyad(x):
 parts=[float(r).as_integer_ratio() for r in x]
 den=max((b for a,b in parts),default=1)
 return [a*(den//b) for a,b in parts],den
def exact(X,R,counts):
 # All binary64 inputs lift exactly to common powers of two.
 ix=[dyad(x) for x in X.T]
 d=math.lcm(*map(int,np.unique(counts)))
 mult=[d//int(k) for k in counts]
 points=[]
 for r in R.T:
  ir,dr=dyad(r)
  m=[(v-dr)*n for v,n in zip(ir,mult)]
  points.append(tuple(Q(sum(t*u for t,u in zip(z,m)),dz*dr*d) for z,dz in ix))
 return points
def ray(a,X,R,w,active,mean=False):
 size=math.hypot(*map(float,a))
 if a!=(0,0):assert size>0 and np.isfinite(size)
 beta=np.zeros(2);err=0.
 if active and size:
  u=-np.array(a,float)/size
  z=np.einsum('ij,j->i',X,u)
  weight=w*z*z
  def grad(t):return t*(22+np.sum(weight/(1+t*z)))-size
  lo=0.;hi=.5;t=hi
  if grad(hi)>0:
   for _ in range(60):
    t=(lo+hi)*.5
    v=grad(t)
    if v>0:hi=t
    elif v<0:lo=t
    else:break
   else:t=(lo+hi)*.5
  beta=t*u
  err=abs(grad(t) if t<.5 else max(grad(t),0))
  assert err<=1.e-9
 shift=np.einsum('ij,j->i',X,beta)
 assert (abs(shift)<=.5+1e-14).all()
 delta=np.array([fsum(w*(r*shift-np.log1p(shift))) for r in R.T])
 objective=np.mean(delta) if mean else max(delta)
 assert objective<=1.e-9
 if active and size:
  check=-size*t+fsum(w*(shift-np.log1p(shift)))
  assert abs(check-objective)<1.e-9 and objective+11*t*t<=1.e-9
 return beta,size,err,delta
def labels(axes,days,h,X,path):
 triples=[examples(axes,days,h,np.concatenate([X,np.roll(X,-1,axis=1)],axis=-1),path[:,:,i]) for i in (1,2,4)]
 s,v,x,_=triples[0];r=np.column_stack([p[-1] for p in triples]);mask=x[:,0]>0
 return s[mask],v[mask],x[mask],r[mask]
def solve(mem,c,key,params,certs):
 if mem:s,v,x,R=map(np.concatenate,zip(*mem))
 else:s=v=np.array([],dtype='datetime64[D]');x=np.empty((0,14));R=np.empty((0,3))
 assert (s<v).all() and (v<c).all() and np.isfinite(R).all() and (R>=0).all()
 days,j,n=np.unique(s,return_counts=True,return_inverse=True)
 w=1/n[j];N=len(days);beta={}
 for i,label in enumerate('VJD'):
  for case in 'RMC':
   k=1+2*i+7*(case=='C')
   X=x[:,k:k+2]
   if case!='M':
    P=exact(X,R,n[j]);a,mix=hull(P)
    rec=dict(**key,rule=label+case)
    for t,p in enumerate(P):
     rec['w'+str(t)]=str(mix[t]);rec['x'+str(t)]=str(p[0]);rec['y'+str(t)]=str(p[1])
    rec['squared']=str(dot(a,a))
    certs.append(rec)
   else:a=combine(P,[Q(1,3)]*3)
   b,size,err,loss=ray(a,X,R,w,N>=22,case=='M')
   beta[label+case]=b
   params.append(dict(**key,rule=label+case,N=N,last=str(v.max()) if len(v) else '',norm=size,t0=b[0],t1=b[1],res=err,l0=loss[0],l1=loss[1],l2=loss[2]))
 return beta
def predict(path,X,beta):
 series=[]
 for r in RULES[5:]:
  k='VJD'.index(r[0])*2+1
  q=X[:,:,k:k+2]
  if r[1]=='C':q=np.roll(q,-1,axis=1)
  t=beta[r if r[1] in 'MC' else r[0]+'R']
  den=1.+q[:,:,0]*t[0]+q[:,:,1]*t[1]
  assert den.min()>=.5-1.e-14 and den.max()<=1.5+1.e-14
  series.append(path[:,:,REF[r[1]]]/den)
 F=np.concatenate([path,np.stack(series,axis=-1)],axis=2)
 assert F.shape[-1]==20 and np.isfinite(F).all() and (F>0).all()
 return F

"""K618 low-rank moment penalty on mature post-query revisions."""
from core614 import *
RULES=['B','XP','Y','Q','S']+[a+b for a in 'MIB' for b in 'RFUC']
def instruments(X,rule):
 v=X[:,:,2]
 a=X[:,:,:3]
 if rule[0]=='M':Z=X[:,:,3:]
 elif rule[0]=='B':
  w=np.where(v>1.e-12,1.,np.where(v< -1.e-12,-1.,0.)).mean(1)
  Z=a*w[:,None,None]
 else:Z=a
 if rule.endswith('C'):
  if rule[0]=='M':Z=np.full_like(Z,1/np.sqrt(3))
  else:Z=np.roll(Z,-1,axis=1)
 return Z.reshape(-1,3)
def mv(V,x):return np.einsum('ij,j->i',V,x)
def gram(V,U):return np.einsum('ij,ik->jk',V,U)
def penalty(q,X,rule):
 if rule in ('Y','S'):return np.zeros((6,6)),np.zeros(6)
 q2=q[:,:,7:] if rule.endswith('U') else q[:,:,:7]
 D=X if rule.endswith('F') else q2[:,:,1:]
 r=np.exp(q2[:,:,0].ravel())
 design=r[:,None]*D.reshape(-1,6)
 A=np.column_stack([design,r-1])
 if rule=='Q':mat=gram(A,A)/17
 else:
  z=instruments(X,rule)
  H=np.eye(3)+gram(z,z)/17
  V=gram(z,A)/17
  mat=gram(V,np.linalg.solve(H,V))
 return mat[:6,:6],mat[:6,6]
def optimize_quad(X,y,w,active,P,f):
 b=np.zeros(X.shape[1])
 if not active:return b,0.
 K=np.eye(6)*22+P
 for _ in range(100):
  fit=mv(X,b);r=w*y*np.exp(-fit)
  gw=mv(K,b)-f
  grad=gw+mv(X.T,w-r)
  err=np.linalg.norm(grad)
  if err<1.e-12:return b,err
  delta=np.linalg.solve(K+gram(X,r[:,None]*X),grad)
  step=1.
  if err>1.e-4:
   t=mv(X,delta)
   while True:
    if step*max(t)<650:
     cost=fsum(r*np.expm1(step*t)-step*t*w)+step*fsum(delta*(.5*step*mv(K,delta)-gw))
     if cost<=-.01*step*fsum(delta*grad):break
    step/=2
    assert step>1.e-18
  b-=delta*step
 raise AssertionError(('Newton',len(y),err))
def diagnostic(q,X,chan,b):
 Z=instruments(X,chan+'R')
 r=np.exp(q[:,:,0].ravel())
 D=q[:,:,1:7].reshape(-1,6)
 t=mv(D,b)
 a=r*(1-t)-1
 e=r*np.exp(-t)-1
 re=r*(np.expm1(-t)+t)
 assert np.min(re)>-1.e-13
 L=np.linalg.cholesky(np.eye(3)+gram(Z,Z)/17)
 def val(v):return np.linalg.norm(np.linalg.solve(L,mv(Z.T,v)/17))
 return dict(linear=val(a),exact=val(e),mean=re.mean(),maximum=re.max())
def train(direct,pairs,c,meta,params,diag=None):
 d=assembled(direct,pairs,c)
 dates,v,x,y,w,q,at,orig=d
 active=min(len(dates),len(at))>=22
 beta={}
 rank=np.linalg.matrix_rank(x,tol=np.linalg.norm(x,2)*1e-10) if len(x) else 0
 for rule in RULES[2:]:
  if rule in ('Y','S'):
   a,r,wt=rows_for(d,'Y' if rule=='Y' else 'JR')
   b,_,err=optimize(a,r,wt,active)
  else:b,err=optimize_quad(x,y,w,active,*penalty(q,orig,rule))
  beta[rule]=b
  if params is not None:params.append(dict(**meta,rule=rule,n=len(v),dates=len(dates),pairs=len(at),last=str(v.max()) if len(v) else '',last_pair=str(at.max()) if len(at) else '',rank=rank,grad=err,**{'b'+str(k):b[k] for k in range(6)}))
 if diag is not None:
  for a in 'MIB':
   for rule in ('Y',a+'R'):diag.append(dict(**meta,signal=a,rule=rule,**diagnostic(q,orig,a,beta[rule])))
 return beta
def forecast(X,xp,B,beta):
 return np.stack([B,xp]+[xp*np.exp(np.einsum('tni,i->tn',X[:,:,1:],beta[r])) for r in RULES[2:]],axis=-1)

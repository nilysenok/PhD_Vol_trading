from core746 import label,H,NAMES,np
from core763 import fields,extra,signals,S,query,ask
from decimal import Decimal as DQ,getcontext
from math import fsum
from functools import lru_cache
getcontext().prec=76
models='JPGHNSM'
channels='XVR'
rules='B XP T P OR'.split()+[k+"_"+r for k in channels for r in models]
def dec(x):return DQ.from_float(float(x))
def readout(p,q,s):
 a=query(p,s);b=ask(q,s)
 x=np.stack([a[:,:,fields.index(k)] if k in fields else b[:,:,extra.index(k)] for k in signals],axis=-1)
 assert not x[:,:,:4][a[:,:,2:5].sum(2)==0].any()
 assert not x[:,:,4:][b[:,:,0]==0].any()
 return a,b,x
def shared(m):return np.repeat(m.all(2,keepdims=True),3,axis=2)
def mass(mask):
 n=mask.sum(1)
 d=n*(n>0).sum(1)[:,None]
 return d
def validate(cut,end_dates):
 assert not end_dates or max(end_dates)<cut
@lru_cache(None)
def kernel(mode):
 def val(i,j):
  hi,ni=divmod(i,17);hj,nj=divmod(j,17)
  if mode=='H' and hi!=hj or mode=='N' and ni!=nj:return 0
  return (1+(hi==hj))*(1+(ni==nj))
 return [[val(i,j) for j in range(51)] for i in range(51)]
@lru_cache(None)
def precision(mode):
 def one(i,j,n,block):
  if block:return int(i==j)*(n+1)
  return 2*((n+1)*int(i==j)-1)
 den=4*4*18
 return [[DQ(22*one(i//17,j//17,3,mode=='H')*one(i%17,j%17,17,mode=='N'))/den for j in range(51)] for i in range(51)]
def solve(A,B,mode='J'):
 a=[row.copy()+[z] for row,z in zip(precision(mode),A)]
 for j,v in enumerate(B):a[j][j]+=v
 for j,row in enumerate(a):
  d=row[j]
  assert d>0
  for line in a[j+1:]:
   if line[j]:
    c=line[j]/d
    for v in range(j+1,52):line[v]-=c*row[v]
 t=[DQ(0)]*51
 for i in reversed(range(51)):
  t[i]=(a[i][-1]-sum(a[i][j]*t[j] for j in range(i+1,51)))/a[i][i]
 rem=[z-b*v for z,b,v in zip(A,B,t)]
 err=max(abs(sum(k*z for k,z in zip(row,rem))-22*v) for row,v in zip(kernel(mode),t))
 assert err<DQ('1e-35'),err
 return t
def moments(rows,col):
 # w = reciprocal of the number of horizons times the number of names on that horizon.
 a=[DQ(0)]*51;b=a.copy();d=0
 for j,x,r,n in rows:
  d+=DQ(1)/n
  v=x[col]
  if v:
   a[j]+=r*v/n
   b[j]+=DQ(v*v)/n
 norm=(sum(b)/d).sqrt() if d else DQ(0)
 if not norm:return norm,a,b
 return norm/S,[v/norm for v in a],[v/(norm*norm) for v in b]
def action(t,val,sigma):
 if not sigma or not val:return 0.
 z=t*int(val)/(sigma*S)
 return float(min(DQ('.5'),max(-DQ('.5'),z)))
def pack(s,v,m,y,XP,x,complete):
 if complete:m=shared(m)
 n=mass(m)
 return [(v[j,i,h],17*int(h)+int(i),x[j,i].tolist(),1-dec(y[j,i,h])/dec(XP[j,i,h]),int(n[j,h])) for j,i,h in zip(*np.where(m))]
def train(full,common,cut):
 result=[]
 for arr in full,common:validate(cut,[r[0] for r in arr])
 a=[r[1:] for r in full];b=[r[1:] for r in common]
 for j in range(3):
  u,A,B=moments(a,2*j);p,Ap,Bp=moments(a,2*j+1);m,Am,Bm=moments(b,2*j)
  J=solve(A,B);P=solve(Ap,Bp);M=solve(Am,Bm)
  vals=[sum(A[i:i+17])/(22+sum(B[i:i+17])) for i in (0,17,34)]
  G=[vals[i//17] for i in range(51)]
  R=[J[i-1 if i%17 else i+16] for i in range(51)]
  result.append([(u,A,B,p,Ap,Bp,m,Am,Bm),(J,P,G,solve(A,B,'H'),solve(A,B,'N'),R,M)])
 return result
def predict(model,x,h):
 result=np.zeros((*x.shape[:2],21))
 for j,((u,A,B,p,Ap,Bp,m,Am,Bm),coef) in enumerate(model):
  for k,theta in enumerate(coef):
   scale=p if k==1 else m if k==6 else u
   if scale:
    for s,i in zip(*np.where(x[:,:,2*j+int(k==1)]!=0)):
     result[s,i,7*j+k]=action(theta[17*h+i],x[s,i,2*j+int(k==1)],scale)
 return result

def unique():
 expect='B XP T P OR X_J X_P X_G X_H X_N X_S X_M V_J V_P V_G V_H V_N V_S V_M R_J R_P R_G R_H R_N R_S R_M'.split()
 assert rules==expect and len(set(rules))==26 and not set(rules[:5])&set(rules[5:])

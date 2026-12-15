"""K598. Independent exact signals, quarterly historical priors and causal replay."""
from math import fsum
from fractions import Fraction
import numpy as np
from core592 import axis,NAMES,H,base,PHI,simulate,forecast,BAD
from core594 import step
SIG='ERT'
RULES=('XP',)+tuple(k+j for k in SIG for j in ('','D','F'))
def move(a,b):
 x,y=float(a).as_integer_ratio();u,v=float(b).as_integer_ratio()
 assert x>0 and u>0
 den=u*y+x*v
 q,r=divmod(2_000_000_000*(u*y-x*v),den)
 return q+int(r*2>den or (r*2==den and q%2))
def daily(ts,p,bad=False):
 # Returns (step count, number of adjacent joins, raw main/control fractions)
 j=(ts.astype('datetime64[s]')-ts.astype('datetime64[D]')).astype(int)//600
 edges=np.flatnonzero((np.diff(ts)==np.timedelta64(10,'m'))&(ts[1:].astype('datetime64[D]')==ts[:-1].astype('datetime64[D]')))+1
 runs=np.split(edges,np.flatnonzero(np.diff(edges)>1)+1) if len(edges) else []
 main=[];ctrl=[];energy=weighted=cnt=slots=0
 for ids in runs:
  series=[move(p[i-1],p[i]) for i in ids]
  for ix,x in zip(ids,series):
   if x:energy+=x*x;weighted+=x*x*int(j[ix]);cnt+=1;slots+=int(j[ix])
  m=len(series)//2
  main.extend(zip(series[0:2*m:2],series[1:2*m:2]))
  ctrl.extend(zip(series[:m],series[m:2*m]))
 def ev(pairs):
  z=sum(x*x+y*y for x,y in pairs)
  nz=sum(x!=0 and y!=0 for x,y in pairs)
  return ((sum(abs(x*x-y*y) for x,y in pairs),z),(sum(x*y<0 for x,y in pairs),nz))
 m=ev(main);c=ev(ctrl)
 pairs=[(m[0],c[0]),(m[1],c[1]),((weighted,energy),(slots,cnt))]
 return len(edges),len(main),len(runs),pairs,bad

def signal(six):
 out=np.full((3,2),-1,np.int8)
 if len(six)!=6 or any(x[4] for x in six):return out
 for j in range(3):
  v=[x[3][j] for x in six]
  if all(a[1] and b[1] for a,b in v):
   for r in (0,1):
    top,bot=v[-1][r]
    out[j,r]=int(sum(top*b[r][1]>bot*b[r][0] for b in v[:5])>=3)
 return out

def features(t,p,name):
 d=t.astype('datetime64[D]');keys,idx=np.unique(d,return_index=True)
 rows=[daily(t[a:b],p[a:b],name=='IRAO' and keys[i]==BAD) for i,(a,b) in enumerate(zip(idx,np.r_[idx[1:],len(t)]))]
 return keys,rows,np.array([signal(rows[i-6:i] if i>=6 else []) for i in range(len(rows))],dtype=np.int8)

def init(axes,c):
 # K595 state at the single start query. All data truncated before fit.
 cut=[(d[d<c],y[d<c]) for d,y in axes]
 _,_,_,pars,_,states,cold=simulate(cut,c,np.array([c]))
 q,v=pars[:,2,:2].T
 return states[:,0,:,-1],q,v,cold

def prior(st,q,v):
 l,z,p,r,t=st
 a=l-.5*q+PHI*z-.5*v
 V=p+q+2*PHI*r+t*PHI**2+(1-PHI**2)*v
 return a,V,np.exp(a+.5*V)
def historical(axes,c,stop):
 st,q,v,cold=init(axes,c)
 starts=np.array([d.searchsorted(c) for d,y in axes])
 ends=np.array([d.searchsorted(stop) for d,y in axes])
 result=[]
 for j in range(max(ends-starts)):
  use=np.flatnonzero((starts+j<ends)&~cold)
  if not len(use):continue
  current=st[:,use]
  a,V,F=prior(current,q[use],v[use])
  ids=starts[use]+j
  Y=np.array([axes[i][1][k] for i,k in zip(use,ids)])
  ratio=Y/F;w=np.exp(-V)*ratio**2
  for r,i in enumerate(use):
   result.append((i,ids[r],axes[i][0][ids[r]],a[r],V[r],F[r],ratio[r],w[r],w[r]-1))
  st[:,use]=step(current,q[use],v[use],Y,np.ones_like(Y),np.ones_like(Y))
 return result

def summarize(rs,ww,pseudo):
 n=len(rs);sz=fsum(ww-1)
 t=(pseudo+sz)/(pseudo+n)
 avg=fsum(rs)/n if n else np.nan
 total=fsum(ww);avgw=total/n if n else np.nan
 mx=max(ww) if n else np.nan
 k=1/max(t,1/22)
 return dict(n=n,sumZ=sz,t=t,k=k,bound=t<1/22,avg=avg,avgw=avgw,cv=avgw/avg**2-1 if avg>0 else np.nan,
             peak=mx,share=mx/total if total>0 else np.nan)
def estimate(history,bits,c):
 results=[];n=len(bits);coef=np.ones((n,3,5))
 for i,x in enumerate(bits):
  s=[row for row in history if row[0]==i and row[2]<c and np.isfinite(row[7])]
  ix=np.array([row[1] for row in s],int)
  r=np.array([row[6] for row in s]);w=np.array([row[7] for row in s])
  for j,label in enumerate(SIG):
   b=x[ix,j]
   assert np.array_equal(b[:,0]>=0,b[:,1]>=0)
   masks=(b[:,0]==0,b[:,0]==1,b[:,1]==0,b[:,1]==1,b[:,0]>=0)
   ok=min(int(u.sum()) for u in masks[:4])>=22
   for l,mask in enumerate(masks):
    record=summarize(r[mask],w[mask],22 if l<4 else 44)
    if ok:coef[i,j,l]=record['k']
    results.append(dict(ticker=NAMES[i],signal=label,cell=l,ok=ok,**record))
 return coef,results
def chosen(coef,bits,measurement):
 a=np.ones((len(coef),len(RULES)))
 for i in range(len(coef)):
  if not np.isfinite(measurement[i]):continue
  for j in range(3):
   u,w=bits[i,j]
   if u>=0:
    a[i,1+j*3:4+j*3]=coef[i,j,[u,2+w,4]]
 return a

def replay(axes,bits,c,dates,coef,measure_last):
 st,q,v,cold=init(axes,c)
 shape=(len(axes),len(RULES))
 st=np.repeat(st[:,:,None],shape[1],axis=2)
 q=np.broadcast_to(q[:,None],shape);v=np.broadcast_to(v[:,None],shape)
 out={h:np.empty((len(dates),len(axes),1+len(RULES))) for h in H}
 t=np.empty((len(dates),len(axes)),np.int8)
 states=[];counter=np.zeros(shape,int)
 for ix,s in enumerate(dates):
  ids=np.array([d.searchsorted(s) for d,_ in axes])
  B,t[ix]=np.array([base(y[:k]) for (_,y),k in zip(axes,ids)]).T
  for h in H:
   out[h][ix,:,0]=B;out[h][ix,:,1:]=np.where(cold[:,None],B[:,None],forecast(st,v,h))
  if ix in (0,len(dates)-1):states.append(st.copy())
  if not measure_last and ix==len(dates)-1:break
  i=np.array([a for a,((d,_),k) in enumerate(zip(axes,ids)) if not cold[a] and k<len(d) and d[k]==s],int)
  if not i.size:continue
  y=np.array([axes[a][1][ids[a]] for a in i])
  sig=np.array([bits[a][ids[a]] for a in i])
  k=chosen(coef[i],sig,y)
  counter[i]+=k!=1
  st[:,i]=step(st[:,i],q[i],v[i],np.broadcast_to(y[:,None],k.shape),k,np.ones_like(k))
 assert all(np.isfinite(a).all() and (a>0).all() for a in out.values())
 return out,t,np.array(states),counter

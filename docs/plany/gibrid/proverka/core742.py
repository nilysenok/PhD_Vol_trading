from core592 import NAMES,H,axis,BAD,np
from core591 import labels
from itertools import combinations
from math import fsum
import pandas as pd
def waves(pos):
 k=len(pos)
 return k,pos[-1] if k else 0,sum(j==i+1 for i,j in zip(pos,pos[1:])),next(u for u in range(23) if 22-u not in pos),sum(v-u for u,v in combinations(pos,2))
def morning(ax,s):
 out=np.full((len(s),17,10),-1,dtype='<i8')
 for i,(ds,y) in enumerate(ax):
  for j,stop in enumerate(ds.searchsorted(s)):
   if stop<44:continue
   win=y[stop-44:stop]
   if not np.isfinite(win).all() or win.min()<0:continue
   q=list(map(int,np.rint(win*1.e12)))
   O=sum(q[:22]);B=sum(q[22:])
   if not min(O,B):continue
   pos=[u for u,v in enumerate(q[22:],1) if 22*v>2*O]
   out[j,i]=(O,B,sum(q[-5:]),q[-2],q[-1],*waves(pos))
 return out
def factors(m):
 O,B,t,a,b,k,last,j,l,dist=m.T
 F=(22*t-5*B)/(22*t+5*B)
 D=(a-b)/np.maximum(1,a+b)
 W=np.full(len(F),np.nan)
 use=k>=2
 W[use]=((6*dist-last*(k*k-1))[use])/(63*k[use]*(k[use]-1))
 return dict(F=F,D=D,W=W)
def contrast(E):
 H=E.shape[1];K=E.sum(1)
 suffix=E[:,::-1].cumsum(1)
 n=H;bs={}
 while n>1:
  w=(n+1)//2
  bs[n]=suffix[:,w-1]/w-suffix[:,n-1]/n
  n=w
 c=(suffix[:,1]*H-2*K)/(2*H)
 assert np.allclose(c,sum(x for k,x in bs.items() if k>2),rtol=0,atol=1.e-14)
 A=K/H;L=E[:,-1];P=bs[2]
 assert np.allclose(L,A+c+P,rtol=0,atol=1.e-14)
 return dict(A=A,L=L,C=c,P=P,lo=K==H,hi=K>0,**{'b'+str(k):x for k,x in bs.items()})
def paths(ax,s,h,m,raw):
 mask=m[:,:,0]>0
 records=[]
 exists=np.zeros(mask.shape,bool)
 broken=np.zeros_like(exists)
 tp=np.full(mask.shape,np.datetime64('NaT','D'));Y=np.full(mask.shape,np.nan)
 for i,(ds,y) in enumerate(ax):
  pos=np.flatnonzero((ds>=s[0])&(ds<=s[-1]))[:-h]
  idx=s.searchsorted(ds[pos])
  exists[idx,i]=True
  tp[idx,i]=ds[pos+h];Y[idx,i]=y[pos+h]
  for j,t in zip(idx,pos):
   if not mask[j,i]:continue
   u=y[t:t+h+1]
   if np.isfinite(u).all():records.append((j,i,np.rint(u*1.e12).astype('i8')))
   else:broken[j,i]=True
 for train in (False,True):
  ref,v=labels(raw,s,h,block_end=s[-1],train=train)
  v=v.astype('datetime64[D]')
  if train:
   np.testing.assert_equal(ref,Y)
   np.testing.assert_equal(v,np.where(np.isfinite(Y),tp,np.datetime64('NaT','D')))
  else:
   np.testing.assert_equal(v,tp)
   np.testing.assert_equal(np.where((np.arange(17)==3)&(v==BAD),np.nan,ref),Y)
 good=exists&mask&~broken
 cov=[]
 for i,name in enumerate(NAMES):
  row=dict(ticker=name,requests=len(s),ready=int(mask[:,i].sum()),pairs=int(exists[:,i].sum()),missing=int((exists&~mask)[:,i].sum()),broken=int(broken[:,i].sum()),valid=int(good[:,i].sum()),wave=int((good&(m[:,:,5]>=2))[:,i].sum()))
  row['paths']=row.pop('pairs')
  assert row['paths']==row['missing']+row['valid']+row['broken']
  cov.append(row)
 j=np.array([t[0] for t in records],int)
 i=np.array([t[1] for t in records],int)
 q=np.array([t[2] for t in records],int).reshape(-1,h+1)
 assert len(i)==good.sum()
 return cov,s[j],i,tp[j,i],m[j,i],q
def moment(s,i,v,x,y,sel,signal,h):
 s=s[sel];i=i[sel];v=v[sel];x=x[sel]
 Y={k:t[sel] for k,t in y.items()}
 days,j,n=np.unique(s,return_counts=True,return_inverse=True)
 dates,ix=np.unique(v,return_inverse=True)
 z=dict(n=len(i),days=len(days),dates=len(dates),names=len(np.unique(i)),nonzero=np.count_nonzero(x),daysC=len(np.unique(s[Y['C']!=0])),daysP=len(np.unique(s[Y['P']!=0])),discord=np.count_nonzero(Y['P']))
 if not len(i):return dict(**z,flag=0)
 w=1/n[j]/len(days)
 assert np.isfinite(x).all()
 z['x']=fsum(w*x)
 def sign(t):return np.where(t>1.e-12,1,np.where(t< -1.e-12,-1,0))
 for k,t in Y.items():
  avg=fsum(w*t)
  if not k.startswith('b'):z[k]=avg
  if k in ['lo','hi']:continue
  by=np.bincount(ix,weights=w*(x-z['x'])*(t-avg))
  u=fsum(by)
  assert abs(u-(fsum(w*x*t)-avg*z['x']))<=1.e-12
  if k.startswith('b'):z[k]=u
  else:
   z['cov'+k]=u
   z['flip'+k]=int(np.sum(sign(u)*sign(u-by)<0))
 assert abs(z['covL']-z['covA']-z['covC']-z['covP'])<1.e-12
 assert abs(z['covC']-fsum(z[k] for k in Y if k.startswith('b') and k!='b2'))<1.e-12
 assert z['lo']<=z['L']+1.e-12 and z['hi']>=z['L']-1.e-12
 rule='AL' if signal=='F' else 'P' if h==1 else 'CP'
 z['flag']=int(all(z['cov'+k]>1.e-12 for k in rule))
 return z

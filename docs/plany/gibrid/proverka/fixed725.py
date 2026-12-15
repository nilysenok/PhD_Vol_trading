from core592 import BAD,NAMES,H,np
from collections import defaultdict
from itertools import combinations
rules='B XP T P OR S V A SD VD AD N L F G H C PX Y'.split()
trip=np.array(list(combinations(range(17),3))).T
def layout(cal,now):
 groups=defaultdict(list)
 keys=[]
 for i,ds in enumerate(cal):
  assert (ds>=np.datetime64('2015-01-01')).all() and (ds[1:]>ds[:-1]).all()
  for k,tr in enumerate(zip(ds,ds[1:],ds[5:])):
   if NAMES[i]=='IRAO' and BAD in tr[1:]:continue
   groups[tr].append((i,k))
 ready=np.zeros((len(now),17),bool)
 idx=np.zeros((len(now),17,34),int)
 masks=[np.zeros(len(ds),int) for ds in cal]
 for members in groups.values():
  if len(members)<13:continue
  total=sum(1<<i for i,k in members)
  for i,k in members:masks[i][k]=total-(1<<i)
  keys.append(members)
 for i,ds in enumerate(cal):
  t=ds.searchsorted(now)
  good=t>=39
  u=t[good,None]+np.arange(-39,-5)
  idx[good,i]=u
  ready[good,i]=(masks[i][u]>0).all(1)
  if NAMES[i]=='IRAO':ready[good,i]&=(ds[u[:,:17]+22]!=BAD).all(1)
  if len(u):
   assert np.all(ds[u+5]<now[good,None]) and np.all(ds[u[:,:17]+22]<now[good,None])
   assert (u[:,17]+22==t[good]).all()
 return ready,idx,keys,masks
def measure(Z,I=None):
 p,q,r=trip
 a,b,c=Z[:,p],Z[:,q],Z[:,r]
 lo=np.minimum(np.minimum(a,b),c);hi=np.maximum(np.maximum(a,b),c)
 md=np.maximum(np.minimum(a,b),np.minimum(np.maximum(a,b),c))
 w=hi-lo;k=(hi-md)-(md-lo)
 j=np.divide(k,w,out=np.zeros_like(w),where=w>0)
 avg=lambda x:np.ascontiguousarray(x).mean(axis=1)
 centered=(w-avg(w)[:,None])*(j-avg(j)[:,None])/3
 D=avg(centered)
 np.testing.assert_allclose(D,(avg(k)-avg(w)*avg(j))/3,atol=1.e-10,rtol=1.e-10)
 np.testing.assert_allclose(avg(Z)-D,avg(md)+avg(w)*avg(j)/3,atol=1.e-10,rtol=1.e-10)
 if I is None:return D
 return D,avg(I*centered),avg(md)
def confirm(a,b):
 def high(z,p,q,r):return (z[:,p]>z[:,q])&(z[:,p]>z[:,r])
 p,q,r=trip
 return np.logical_or.reduce([high(a,*x)&high(b,*x) for x in ((p,q,r),(q,p,r),(r,p,q))])
def actions(short,long,M):
 Z=short.mean(2)
 avg=lambda x:np.ascontiguousarray(x).mean(axis=1)
 def actions1(s):
  z,m=Z[:,s],M[:,s];a,b=short[:,s,0],short[:,s,1]
  I=confirm(a,b)
  dz,extra,med=measure(z,I)
  dx=measure(z-m)
  N=avg(z);S=N-dz
  return (S,S+extra,N-dx),(N,dz,dx,avg(I)),med
 fresh,details,med=actions1(slice(17,None))
 prev,past,_=actions1(slice(17))
 m,dz,dx,rate=details
 dm=measure(M[:,17:])
 raw=np.column_stack([*fresh,*prev,m,*avg(short[:,17:]).T,past[0],avg(long),fresh[0]+rate*dz,m-dm,med])
 return raw,np.column_stack([m,dz,dx,dm,rate])
def produce(cal,now,days,rv,xp):
 good,idx,keys,masks=layout(cal,now)
 short=[];long=[];med=[]
 for i,d in enumerate(cal):
  pos=days.searchsorted(d)
  np.testing.assert_equal(days[pos],d)
  R=np.full((len(d),3),np.nan)
  for j,h in enumerate(H):R[:-h,j]=rv[i][h:]/xp[pos[:-h],i,j]
  short.append(R[:,:2]);long.append(R[:,2]);med.append(np.full(len(d),np.nan))
 for members in keys:
  vals=np.array([short[i][k].mean() for i,k in members])
  n=len(vals)-1
  sorted_vals=np.sort(vals)
  for (i,k),v in zip(members,vals):
   a,b=(n-1)//2,n//2
   med[i][k]=(sorted_vals[a+int(v<=sorted_vals[a])]+sorted_vals[b+int(v<=sorted_vals[b])])/2
 raw=np.ones((*good.shape,14));stats=np.full((*good.shape,5),np.nan)
 for i in range(17):
  dates=np.flatnonzero(good[:,i])
  for batch in range(0,len(dates),64):
   d=dates[batch:batch+64];ind=idx[d,i]
   raw[d,i],stats[d,i]=actions(short[i][ind],long[i][ind[:,:17]],med[i][ind])
 assert np.isfinite(raw).all()
 mult=1.+17/39*(np.clip(raw,0.,2.)-1.)
 return good,raw,stats,mult

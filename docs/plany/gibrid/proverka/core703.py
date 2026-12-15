from core592 import NAMES,H,BAD
import numpy as np
from math import fsum,isfinite
import hashlib
FLAGS='CPMBLD'
BANDS='empty tied upper lower above8'.split()
def mean(y,j):
 if j<44:return np.nan
 z=0.
 for a in y[j-44:j-22]:z+=float(a)
 return z/22 if isfinite(z) and z>0 else np.nan
def peer(v):
 a=sum(2<x<=4 for x in v)
 b=sum(4<x<=8 for x in v)
 top=max(v)
 return a>b,top>4,(a==b==0,a==b>0,b>a,a>b,top>8)
def observe(ax,days,xp):
 assert xp.shape==(len(days),17,3) and np.isfinite(xp).all() and (xp>0).all()
 status=np.zeros(xp.shape+(8,),np.uint8)
 bands=np.zeros(xp.shape+(5,),np.uint8)
 q=np.full_like(xp,np.nan)
 idx=np.zeros((len(days),17),int)
 curs=[0]*17
 ratios=[[] for i in ax]
 cache={}
 for t,s in enumerate(days):
  for i,(ds,y) in enumerate(ax):
   k=curs[i]
   while k<len(ds) and ds[k]<s:
    assert not y[k]<0
    a=float(y[k])/mean(y,k)
    ratios[i].append(a)
    if isfinite(a):cache.setdefault(ds[k],{})[i]=a
    k+=1
   curs[i]=idx[t,i]=k
  for i,(ds,y) in enumerate(ax):
   k=curs[i]
   if k<66:continue
   for m,h in enumerate(H):q[t,i,m]=mean(y,k+h)
   row=cache.get(ds[k-1],{})
   if len(row)!=17 or not all(map(isfinite,ratios[i][-22:])):continue
   a,b,c=sorted(ratios[i][-22:])[-3:]
   if a<=0:continue
   window=sorted(map(float,y[k-23:k-1]))
   if not all(map(isfinite,window)):continue
   C=y[k-1]>(window[10]+window[11])/2
   p,B,counts=peer([r for j,r in row.items() if j!=i])
   for m,h in enumerate(H):
    f=q[t,i,m]
    if not isfinite(f):continue
    status[t,i,m]=(1,xp[t,i,m]/f>1,C,p,c>2*b,B,c>4,b>2*a)
    bands[t,i,m]=counts
 return idx,q,status,bands
def seal(meta,ax,days,snapshot):
 idx,q,status,bands=snapshot
 rows=[];keys={}
 for i,(ds,y) in enumerate(ax):
  lookup={d:k for k,d in enumerate(ds)}
  for m,h in enumerate(H):
   x=status[:,i,m]
   pairs=usable=0
   for t,d in enumerate(days):
    if d not in lookup:continue
    k=lookup[d];assert k==idx[t,i]
    j=k+h
    if j>=len(ds) or (NAMES[i]=='IRAO' and ds[j]==BAD):continue
    v=ds[j];assert str(v)[:4]==str(meta['year'])
    pairs+=1
    if np.isfinite(q[t,i,m]):
     assert q[t,i,m]==keys.setdefault((i,v),q[t,i,m])
    usable+=int(x[t,0])
   n=x.sum(0)
   assert n[0]==bands[:,i,m,:4].sum() and usable>0
   rows.append(dict(**meta,h=h,ticker=NAMES[i],requests=len(days),valid=n[0],pairs=pairs,usable=usable,
    **dict(zip('Z'+FLAGS,n[1:])),**dict(zip(BANDS,bands[:,i,m].sum(0))),sha256=hashlib.sha256(x.tobytes('C')).hexdigest()))
 return rows
def link(meta,ax,days,snapshot):
 idx,q,status,_=snapshot
 triples=[];annual=[];counts=[];contrasts=[]
 matched=[{} for _ in NAMES]
 for m,h in enumerate(H):
  key=dict(**meta,h=h);data=[]
  for i,(ds,y) in enumerate(ax):
   for j in range(h,len(ds)):
    d=ds[j-h];v=ds[j]
    if d<days[0] or (NAMES[i]=='IRAO' and v==BAD):continue
    t=days.searchsorted(d)
    f=q[t,i,m]
    if not isfinite(f):continue
    a=float(y[j]);ev=int(a>4*f)
    assert isfinite(a) and a>=0
    code=status[t,i,m]
    orig=matched[i].setdefault(v,[(a,f,ev),0])
    assert orig[0]==(a,f,ev)
    if not code[0]:continue
    orig[1]+=1
    data.append((i,v,ev,a/f,*code[1:]))
  evs=[d[1] for d in data if d[2]]
  annual.append(dict(**key,ordinary=len(data)-len(evs),events=len(evs),dates=len(set(evs)),usable=len(data)))
  for j,flag in enumerate(FLAGS):
   split={(i,z,b):[] for i in range(17) for z in range(2) for b in range(2)}
   for row in data:split[row[0],row[4],row[5+j]].append(row)
   saved={}
   for (i,z,b),v in split.items():
    plain=[x[3] for x in v if not x[2]]
    excess=[x[3]-4 for x in v if x[2]]
    N0,N1,S0,S1=len(plain),len(excess),fsum(plain),fsum(excess)
    counts.append(dict(**key,ticker=NAMES[i],Z=z,flag=flag,value=b,N0=N0,N1=N1,S0=S0,S1=S1))
    saved[i,z,b]=[(N0,S0),(N0+N1,N1),(N1,S1)]
   for l,tar in enumerate('cpm'):
    cells=[];twos=[];weights=[];delta=[]
    vsets=[set(),set()];esets=[set(),set()]
    for i in range(17):
     for z in range(2):
      (n,u),(r,v)=[saved[i,z,b][l] for b in range(2)]
      if not n*r:continue
      cells.append(i)
      if min(n,r)>=2:twos.append(i)
      weights.append(n*r/(n+r));delta.append((v/r-u/n)*weights[-1])
      for b in range(2):
       for x in split[i,z,b]:
        if (l==0 and x[2]) or (l==2 and not x[2]):continue
        vsets[b].add(x[1])
        if x[2]:esets[b].add(x[1])
    weight=fsum(weights);val=fsum(delta)/weight if weight else None
    v0,v1=map(len,vsets);e0,e1=map(len,esets)
    passed=int(weight>0 and val>1e-10 and len(set(twos))>=9 and min(v0,v1)>=5 and (l!=1 or min(e0,e1)>=5))
    contrasts.append(dict(**key,flag=flag,target=tar,delta=val,weight=weight,cells=len(cells),names=len(set(cells)),
      cells2=len(twos),names2=len(set(twos)),v0=v0,v1=v1,e0=e0,e1=e1,passed=passed))
 for i,x in enumerate(matched):
  common=[pair[2] for pair,n in x.values() if n==3]
  triples.append(dict(**meta,ticker=NAMES[i],n=len(common),events=sum(common)))
 return dict(triples=triples,annual=annual,counts=counts,contrasts=contrasts)

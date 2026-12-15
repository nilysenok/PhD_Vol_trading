"""K607. Independent pair geometry, support and component estimates."""
from core603 import signals,flags,NAMES,H,gains,labels
from math import fsum,sqrt
from itertools import combinations
import numpy as np
RULES=['B','XP']+[m+s for m in 'SGI' for s in 'RHVTQOE']
FIELDS='complete E C U T S G I HS HG HI VS VG VI'.split()
BIT={'S':2,'G':0,'I':1}
def split_pair(e,a,b):
 first,second=sorted((min(e,a),min(e,b)))
 return first,second-first,e-second
def geometry(z,others):
 assert len(others)==16
 e=max(z-4.,0.);c=min(z,4.)
 n=sum(a is not None for a in others)
 complete=n*(n-1)//2
 t=e*complete/120;u=e*(120-complete)/120
 if e==0 or complete==0:return [complete,e,c,u,t]+[0.]*9
 positive=[x for x in others if x is not None and x>0]
 v=0.
 if positive:
  lo,hi=min(positive),max(positive)
  v=min(hi,max(lo,lo+fsum(x-lo for x in positive)/len(positive)))
 packs=[[],[],[]]
 for a,b in combinations(others,2):
  if a is None or b is None:continue
  packs[0].append(split_pair(e,a,b))
  for group,height in [(1,e),(2,v)]:
   packs[group].append(split_pair(e,height if a else 0.,height if b else 0.))
 out=[complete,e,c,u,t]
 for sample in packs:
  assert len(sample)==complete
  mean=[xs[0] if complete==120 and min(xs)==max(xs) else fsum(xs)/120 for xs in zip(*sample)]
  assert abs(fsum(mean)-t)<=2e-15*max(1.,t)
  assert abs(fsum([*mean,u,c])-z)<=3e-15*max(1.,z)
  out+=mean
 return out
def marked(data):
 lookup={}
 for i,(s,v,z,k) in enumerate(data):
  for day,y in zip(v,z):
   vec=lookup.setdefault(day,[None]*17)
   assert vec[i] is None
   vec[i]=max(float(y)-4.,0.)
 for i,(s,v,z,k) in enumerate(data):
  rows=[geometry(y,lookup[day][:i]+lookup[day][i+1:]) for day,y in zip(v,z)]
  yield s,v,z,k,np.asarray(rows,dtype=float).reshape(-1,len(FIELDS))
def estimate(z,x,L,channel):
 n=len(z);k=int((L>0).sum());r=fsum(L)
 assert ((L>=0)&(L<=z)).all()
 rate=k/n if n else 0.;height=r/k if k else 0.;theta=r/n if n else 0.
 rootN=sqrt(n);rootK=sqrt(k)
 rest=(1.+fsum(z-L))/(n+1)
 params=dict(n=n,hits=k,mass=r,p=rate,m=height,theta=theta,r=rest)
 freq=[];mag=[];plain=[];weights=[]
 for bit in (0,1):
  subset=L[x==bit]
  number=len(subset);pos=int((subset>0).sum());total=fsum(subset)
  px=(pos+rootN*rate)/(number+rootN) if n else 0.
  mx=(total+rootK*height)/(pos+rootK) if k else 0.
  qx=(total+rootN*theta)/(number+rootN) if n else 0.
  freq.append(px);mag.append(mx);plain.append(qx);weights.append((number+1)/(n+2))
  params.update({key+str(bit):v for key,v in dict(n=number,hits=pos,mass=total,p=px,m=mx,q=qx).items()})
 params['ready']=n>=22 and 0<k<n and params['n0']>0 and params['n1']>0
 f,a=np.array(freq),np.array(mag)
 both=f*a;prob=f*height;size=a*rate
 levels=np.stack([dict(S=both,G=prob,I=size)[channel],plain,size if channel=='G' else prob])+rest
 norm=(levels*np.asarray(weights)).sum(1)
 factor=levels/norm[:,None]
 assert np.max(abs((factor*np.asarray(weights)).sum(1)-1))<1.e-14
 if not params['ready']:factor[:]=1.
 return params,factor
def predict(z,k,history,xp,K,channel):
 bit=BIT[channel];feature=(k>>bit)&1;obs=(K>>bit)&1
 masks=(K[:,0]>=0)
 result=np.tile(xp[:,None],(1,7))
 stat={}
 for tag,field in [('R',channel),('H','H'+channel),('V','V'+channel),('T','T')]:
  s,m=estimate(z,feature,history[:,FIELDS.index(field)],channel)
  stat[tag]=(s,m)
  j='RHVT'.index(tag)
  result[masks,j]*=m[0,obs[masks,0]]
  if tag=='R':
   result[masks,4]*=m[1,obs[masks,0]]
   result[masks,5]*=m[2,obs[masks,0]]
   result[masks,6]*=m[0,obs[masks,1]]
 assert np.isfinite(result).all() and (result>0).all()
 return result,stat

from core592 import NAMES,H,BAD
import numpy as np
from math import fsum
eps=1.e-10
def sign(x):
 if x is None:return None
 return int(x>eps)-int(x< -eps)
def panel(axis,y):
 start,end=map(np.datetime64,[f'{y}-01-01',f'{y+1}-01-01'])
 ds=[a[(a>=start)&(a<end)] for a in axis]
 assert all(np.all(a[:-1]<a[1:]) for a in ds)
 s=np.unique(np.concatenate(ds))
 v=np.full((len(s),17,3),np.datetime64('NaT','D'))
 for i,a in enumerate(ds):
  for j,h in enumerate(H):
   d=a[h:]
   ok=(d!=BAD) if NAMES[i]=='IRAO' else np.ones(len(d),bool)
   v[s.searchsorted(a[:-h][ok]),i,j]=d[ok]
 keep=~np.isnat(v).any(axis=(1,2))
 u=s[keep];w=v[keep]
 assert len(u)>=22 and (u[:,None,None]<w).all() and (w<end).all()
 fields=dict(requests=len(s),complete=len(u),first=str(u[0]),last=str(u[-1]),vmax=str(w.max()),split=int((w!=w[:,:1,:]).any(axis=(1,2)).sum()))
 return fields,s,keep,w
def state(xp,t):
 assert (xp>0).all() and (t>0).all()
 q=np.rint(xp*1.e12)
 x=np.tanh(np.log(t/xp))
 return q[:,:,2]<q[:,:,0],x-x.mean(1,keepdims=True)
def prof(r,z):
 m=fsum(r)
 return fsum(r*z)/m-fsum(z)/len(z) if m>0 else None
def profile(r,z,c,v):
 n=len(r)
 assert len(np.unique(v))==n and (r>=0).all()
 val=(r-1)*z
 a=dict(n=n,m=fsum(r)/n,Z=fsum(z)/n,d=fsum(val)/n,l=prof(r,z))
 if a['l'] is not None:assert abs(a['m']*a['l']+(a['m']-1)*a['Z']-a['d'])<1e-11
 for j in ('0','1'):
  part=val[c==int(j)];a['p'+j]=len(part)/n;a['d'+j]=fsum(part)/len(part) if len(part) else None
 omit={d:prof(r[v!=d],z[v!=d]) for d in v}
 return a,omit
def spread(a,omit,union):
 l=[omit.get(d,a['l']) for d in union]
 known=[x for x in l if x is not None]
 sig=sign(a['l'])
 a.update(lo=min(known,default=None),hi=max(known,default=None),undefined=len(l)-len(known),fragile=sum(sig in (-1,1) and sign(x)!=sig for x in known))
def change(a,b):
 f=w=n=0.;common=0
 for j in ('0','1'):
  p,q=a['p'+j],b['p'+j]
  x,y=a['d'+j],b['d'+j]
  if p*q:
   common+=1;f+=(q-p)*(x+y)/2;w+=(q+p)*(y-x)/2
  else:n+=q*y if q else (-p*x if p else 0.)
 diff=b['d']-a['d']
 assert abs(diff-f-w-n)<1.e-11
 level=(b['m']-1)*b['Z']-(a['m']-1)*a['Z']
 x,y=a['l'],b['l']
 reaction=mass=None;flip=stable=False
 if x is not None and y is not None:
  reaction=(b['m']+a['m'])*(y-x)/2
  mass=(b['m']-a['m'])*(y+x)/2
  assert abs(diff-level-reaction-mass)<1.e-11
  flip=sign(x)*sign(y)<0;stable=sign(x)*sign(y)>0
 robust=flip and not any(g['undefined'] or g['fragile'] for g in (a,b))
 return dict(common=common,F=f,W=w,N=n,reaction=reaction,mass=mass,level=level,flip_d=int(sign(a['d'])*sign(b['d'])<0),flip_l=int(flip),stable_l=int(stable),robust=int(robust))
def annual(items):
 union=sorted(set().union(*(set(o) for _,o in items)))
 for a,o in items:spread(a,o,union)
 return items,union
def compare(old,new):
 assert not set(old[1]).intersection(new[1])
 out=[change(a,b) for (a,_),(b,_) in zip(old[0],new[0])]
 peak=excluded=0;date=''
 for items,days in (old,new):
  for day in days:
   drops=0
   for (a,o),row in zip(items,out):
    if not row['flip_l']:continue
    value=o.get(day,a['l'])
    if value is None:
     excluded+=1;break
    drops+=int(sign(value)!=sign(a['l']))
   else:
    if drops>peak:peak=drops;date=str(day)
 summary={k:fsum(abs(g[k]) for g in out)/len(out) for k in 'FWN'}
 for k in ('flip_d','flip_l','robust'):summary[k]=sum(g[k] for g in out)
 summary.update(partial=sum(g['common']<2 for g in out),missing=sum(g['mass'] is None for g in out),S=sum(g['common']==2 and abs(g['F'])>abs(g['W'])+abs(g['N'])+eps for g in out),V=sum(g['flip_d']*g['stable_l'] for g in out),A=peak,date=date,excluded=excluded)
 for k in 'SVA':summary['pass'+k]=int(summary[k]>=9)
 return out,summary

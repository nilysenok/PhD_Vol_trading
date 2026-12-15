from core777 import np,U,NAMES,Fraction
from math import lcm
signals=('M','I','L','WM','WI','Q')
def exact(a):
 assert all(-2**63<=t<2**63 for t in a.flat)
 return a.astype('<i8',order='C')
def vector(rec):
 if not rec[:,0].all():return [[0]*6 for _ in range(17)]
 rows=[]
 for j,w,F,S,L,H in rec.tolist():
  assert F>0 and w==U
  r=round(Fraction(H*F,U))-U
  rows.append([r,round(Fraction(r*L,F)),H-U,round(Fraction(r*S,F))])
 mass=[sum(c) for c in zip(*rows)]
 out=[]
 for a in rows:
  d=[17*x-t for x,t in zip(a,mass)]
  out.append([mass[0]-a[0],d[0],d[1],mass[2]-a[2],d[2],d[3]])
 assert all(sum(x[k] for x in out)==0 for k in [1,2,4,5])
 return out
def window(s,ds,dates,hit):
 # positions of the facts, retaining every unavailable session in the clock
 t=ds.searchsorted(s)
 return [set(dates[max(0,t-a):max(0,t-b)])&hit for a,b in [(21,0),(42,21)]]
def pair(s,axes,days,r):
 hit=set(np.flatnonzero(r[:days.searchsorted(s),:,0].all(1)).tolist())
 o=p=hit
 for d,y in axes:
  ds=d[(d>=days[0])&(d<s)]
  a,b=window(s,ds,days.searchsorted(ds).tolist(),hit)
  o=o&a;p=p&b
 assert not o.intersection(p)
 return sorted(o),sorted(p)
def agg(o,p,vec):
 ans=np.zeros((17,6,5),object)
 if o and p:
  w=np.concatenate([vec[o].astype(object)*len(p),vec[p].astype(object)*(-len(o))])
  ans[...,0]=w.sum(0);ans[...,1]=abs(w).sum(0)
  ans[...,2]=w.min(0);ans[...,3]=w.max(0);ans[...,4]=abs(w[:len(o)]).sum(0)
  assert (abs(ans[...,0])<=ans[...,1]).all() and (ans[...,4]<=ans[...,1]).all()
  assert not ans[:,[1,2,4,5],0].sum(0).any()
 return exact(ans)
def positions(days,axes,r,vec,s):
 a=np.zeros((len(s),42),'<i8')
 g=np.zeros((len(s),17,6,5),'<i8')
 for j,t in enumerate(s):
  o,p=pair(t,axes,days,r)
  for off,u in [(0,o),(21,p)]:
   if u:a[j,off:off+len(u)]=np.array(u)+1
  g[j]=agg(o,p,vec)
 return a,g
def describe(a,g):
 z=np.count_nonzero(a[:,:21],axis=1);w=np.count_nonzero(a[:,21:],axis=1)
 active=z*w>0;size=int(active.sum())
 used={}
 denom=lcm(*range(1,22))
 for row in a[active]:
  for side,r in enumerate([row[:21],row[21:]]):
   n=int(np.count_nonzero(r))
   for j in r[:n]:
    state=used.setdefault(j,[0,0,0])
    state[side]+=1;state[2]+=(1-2*side)*(denom//n)
 v=list(used.values())
 rec=dict(days=len(a),active=size,both=int((z*w==441).sum()),o=z.sum(),p=w.sum(),unique=len(v),maximum=max((o+p for o,p,m in v),default=0),maxo=max((o for o,p,m in v),default=0),maxp=max((p for o,p,m in v),default=0),switched=sum(o*p>0 for o,p,m in v),net=sum(abs(m) for o,p,m in v)/denom)
 rows=[]
 scale=(z*w).tolist()
 for i,name in enumerate(NAMES):
  for j,k in enumerate(signals):
   x,b,lo,hi,_=g[:,i,j].T.astype(object)
   peak=np.maximum(abs(lo),abs(hi))
   ref=g[:,i,(j+3)%6,0].astype(object)
   sums=lambda q:sum(t*(denom**2//d) for t,d in zip(q,scale) if d)/(16*U*denom**2)
   rows.append(dict(ticker=name,signal=k,days=len(a),active=size,pos=(x>0).sum(),neg=(x<0).sum(),stablepos=((x>0)&(x>hi)).sum(),stableneg=((x<0)&(x<lo)).sum(),half=((b>0)&(2*peak>=b)).sum(),opposite=(x*ref<0).sum(),absolute=sums(abs(x)),peak=sums(peak)))
 return rec,rows

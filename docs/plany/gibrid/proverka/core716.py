from core711 import *
from fractions import Fraction
from itertools import product
from functools import lru_cache
def category(p,q):
 return int(q>p),int(p>q),int(q>2*p)*8+int(p>2*q)*4+int(q>4*p)*2+int(p>4*q)
def options(p,q):
 p,q=int(p),int(q)
 if min(p,q)>=0:return {category(p,q)}
 if max(p,q)<0:return {category(i,j) for i,j in product(range(6),repeat=2)}
 t=max(p,q)
 points={0}
 for r in (1,2,4):points.update((t//r,t//r+1,r*t,r*t+1))
 return {category(x,q) if p<0 else category(p,x) for x in points}
def finish(state):
 u,d,a=state
 return 32*(u>=8)+16*(d>=8)+4*(a&3)+3*((a&12)==12)
def masks(pairs):
 states={(0,0,0)}
 for p,q in pairs:
  step=options(p,q)
  states={(min(8,a+u),min(8,b+d),c|h) for a,b,c in states for u,d,h in step}
 return sum(1<<k for k in set(map(finish,states)))
@lru_cache(None)
def expand(mask):
 ids=[k for k in range(64) if mask>>k&1]
 assert ids
 out=[]
 for c in range(3):
  axes=[(a>>(4-2*c))&3 for a in ids]
  J=sum(1<<j for j in set(axes))
  if c==2:assert J in (1,8,9)
  plus=np.array(axes)//2;minus=np.array(axes)%2
  d=plus-minus if c!=2 else plus;e=plus+minus if c!=2 else plus
  out.append([J,d.min(),d.max(),e.min(),e.max()])
 return out
def bounds(x,j,k):
 r={}
 for col,label in enumerate('de'):
  lo,hi=[],[];n=[]
  for group in range(2):
   g=x==group;n.append(int(g.sum()));a=[];b=[]
   for code in j[g]:
    vals=[(u if k==2 else u+(1 if col else -1)*v) for u,v in product(range(2),repeat=2) if int(code)&(1<<(2*u+v))]
    a.append(min(vals));b.append(max(vals))
   lo.append(sum(a));hi.append(sum(b))
  if min(n):
   lower=lo[1]*n[0]-hi[0]*n[1];upper=hi[1]*n[0]-lo[0]*n[1]
   a,b,s=lower/(n[0]*n[1]),upper/(n[0]*n[1]),int(lower>0)-int(upper<0)
  else:a=b=s=None
  r.update({label+'lo':a,label+'hi':b,label+'sign':s})
 if k==2:assert all(r['d'+a]==r['e'+a] for a in ('lo','hi','sign'))
 return r
def describe(x,details,k):
 j=details[:,0]
 freq=np.bincount(16*x+j,minlength=48).reshape(3,16)
 out={f'x{i}j{z}':freq[i,z] for i in range(3) for z in range(1,16)}
 assert sum(out.values())==len(x)
 r=bounds(x,j,k)
 if r['dlo'] is not None:
  left=details[x==1,1].mean()-details[x==0,2].mean()
  right=details[x==1,2].mean()-details[x==0,1].mean()
  assert abs(left-r['dlo'])<1.e-12 and abs(right-r['dhi'])<1.e-12
 return dict(pairs=len(x),**out,**r)
def label_times(ax,days,cut):
 clipped=[(d[d<cut],y[d<cut]) for d,y in ax]
 d=np.unique(np.concatenate([t for t,y in clipped]));q,_=lookup(clipped,d)
 V=labels(days,[t for t,y in clipped],cut)
 cache={}
 for l,h in enumerate(H):
  pos,i=np.nonzero(~np.isnat(V[:,:,l]));s=days[pos];v=V[pos,i,l];w=v.copy()
  for k,(t,y) in enumerate(clipped):
   ok=i==k;index=t.searchsorted(s[ok])
   np.testing.assert_equal(t[index+h],v[ok]);w[ok]=t[index+h-1]
  assert ((s<=w)&(w<v)&(v<cut)).all()
  if h==1:np.testing.assert_equal(s,w)
  keys=list(zip(i,d.searchsorted(w),d.searchsorted(v)))
  packed=[]
  for code in keys:
   if code not in cache:
    r,b,e=code
    known=[(int(p),int(z)) for j,(p,z) in enumerate(zip(q[b],q[e])) if r!=j]
    cache[code]=masks(known)
   packed.append(cache[code])
  details=np.array([expand(u) for u in packed],dtype=int).reshape(len(v),3,5)
  yield h,pos,i,v,np.array(packed,dtype='<u8'),details,q[d.searchsorted(w)],q[d.searchsorted(v)]
def maskstats(w,v,j,mask):
 cols=np.arange(17)!=j;p=w[:,cols];q=v[:,cols]
 partial=((p<0)|(q<0)).any(1)
 return dict(pairs=len(p),full=(~partial).sum(),partial=partial.sum(),only_w=((p<0)&(q>=0)).sum(),only_v=((p>=0)&(q<0)).sum(),both=((p<0)&(q<0)).sum(),zero_zero=((p==0)&(q==0)).sum(),zero_up=((p==0)&(q>0)).sum(),zero_down=((p>0)&(q==0)).sum(),sha256=hashlib.sha256(mask.astype('<u8').tobytes()).hexdigest())
def run(ax,year,br):
 s=np.unique(np.concatenate([d for d,y in ax]));s=s[s>=np.datetime64('2015-01-01')]
 X=present(ax,s)[:,:,1:]
 for j,(d,y) in enumerate(ax):
  alter=list(ax);alter[j]=(d,np.where(np.isfinite(y),0.,y))
  np.testing.assert_equal(present(alter,s)[:,j,1:],X[:,j])
 log=[];rows=[];support=[];gates=[]
 periods=[('past',b) for b in [*pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'),pd.Period(year,freq='Y')]]+[('year',pd.Period(y,freq='Y')) for y in range(2015,year+1)]
 for kind,b in periods:
  cut=np.datetime64(b.start_time,'D');end=np.datetime64(b.end_time,'D')+1
  now=np.flatnonzero((s>=cut)&(s<end))
  for j in now[[0,-1]]:
   sub=[(t[t<s[j]],y[t<s[j]]) for t,y in ax]
   np.testing.assert_equal(present(sub,s[[j]])[0,:,1:],X[j])
  past=kind=='past'
  u=s[s<cut] if past else s[now]
  for h,pos,i,v,mask,fields,old,new in label_times(ax,u,cut if past else end):
   key=dict(branch=br,block=str(b),h=h)
   for j,name in enumerate(NAMES):
    who=i==j
    log.append(dict(**key,kind=kind,ticker=name,**maskstats(old[who],new[who],j,mask[who])))
   for k,ch in enumerate(CH):
    x=X[s.searchsorted(u[pos]),i,k];z=fields[:,k]
    good=(x<2)&np.isin(z[:,0],[1,2,4,8])
    hdr=dict(**key,channel=ch)
    if past:
     orig=len(np.unique(pos[good]));pool=len(np.unique(v[good]))
     margins={label+str(bi):len(np.unique(v[good&(t==value)])) for label,t,levels in [('x',x,(0,1)),('d',z[:,1],(0 if k==2 else -1,1))] for bi,value in enumerate(levels)}
     enough=min(orig,pool)>=22 and min(margins.values())>=2
    for j,name in enumerate(NAMES):
     who=i==j
     rows.append(dict(**hdr,kind=kind,ticker=name,**describe(x[who],z[who],k)))
     if past:
      count=(X[now,j,k]<2).sum();n=good[who].sum()
      support.append(dict(**hdr,ticker=name,pairs=n,usable=count,origins=orig,pooled=pool,**margins,active=int(enough and count>0 and n>0)))
 for (h,ch),g in pd.DataFrame(support).groupby(['h','channel']):
  m=g.groupby('block',sort=False).active.min().values
  wins=m[:-1].sum();n=len(m)-1
  gates.append(dict(branch=br,h=h,channel=ch,n=n,wins=wins,outer=m[-1],passed=int(m[-1] and 4*wins>=3*n)))
 return dict(masks=log,rows=rows,support=support,gate=gates)

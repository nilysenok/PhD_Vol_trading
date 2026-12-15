from core711 import *
from math import fsum
FAM={ch:ch+'R' for ch in CH}
RULES='B XP T P OR'.split()+[ch+v for ch in CH for v in 'HRMLXW']
def classify(q,h):
 def count(mask):return mask.sum(1,keepdims=True)-mask
 valid=count((q>=0)&(h>0))==16
 n=count(2*q>h)
 e=np.stack([n>=8,count(q>2*h)>0,(count(q>h)>0)&(count(4*q<h)>0)],2).astype('i1')
 return e,n,valid
def inputs(ax,days):
 d=np.unique(np.concatenate([t for t,y in ax]+[days]))
 t=d.searchsorted(days)
 z=np.zeros((len(days),17,3,5),'i1')
 keep=np.where(t>=4)[0]
 if not len(keep):return z
 q,_=lookup(ax,d)
 active=np.ones((len(keep),17),bool)
 for lag in (4,2):
  pos=t[keep]-lag;start=d[pos]
  m=np.full((len(pos),17),-1,dtype='i8')
  for j,(u,y) in enumerate(ax):
   k=u.searchsorted(start);ok=np.where(k>=22)[0]
   w=y[k[ok,None]-22+np.arange(22)]
   h=np.rint(w*1.e12)
   i=np.isfinite(h).all(1)&(h>=0).all(1)
   m[ok[i],j]=np.sort(h[i],axis=1)[:,10:12].sum(1).astype('i8')
  U,n,u=classify(q[pos],m);W,p,w=classify(q[pos+1],m)
  active&=u&w
  if lag==4:z[keep,:,:,4]=W-U
  else:
   z[keep,:,:,1]=U+W;z[keep,:,:,2]=W-U
   z[keep,:,:,3]=(abs(n-p)>=4)[:,:,None]
 z[keep,:,:,0]=active[:,:,None]
 z[keep]*=active[:,:,None,None]
 assert ((abs(z[:,:,:,2])==1)==(z[:,:,:,1]==1)).all()
 return z
def schedule(ax,dates,c,now,hist,X=None):
 if X is None:X=inputs(ax,dates)
 cut=dates.searchsorted(c)
 current=X[dates.searchsorted(now)]
 past=[(d[d<c],y[d<c]) for d,y in ax]
 V=labels(dates[:cut],[d for d,y in past],c)
 bank={}
 for m,h in enumerate(H):
  xp=hist[h]
  assert xp.shape==(cut,17)
  a,i=np.nonzero(~np.isnat(V[:,:,m])&(X[:cut,:,0,0]>0))
  v=V[a,i,m]
  assert (v<c).all() and (dates[a]<v).all()
  y0=np.zeros(len(v))
  for j,(d,y) in enumerate(past):
   mask=i==j
   p=d.searchsorted(dates[a[mask]])
   np.testing.assert_equal(d[p+h],v[mask]);y0[mask]=y[p+h]
  r=y0/xp[a,i]
  assert np.isfinite(r).all() and (r>=0).all()
  origins=len(np.unique(a));pooled=len(np.unique(v))
  for k,ch in enumerate(CH):
   old=X[a,i,k];x=current[:,:,k];direction=old[:,2]
   dn=len(np.unique(v[direction==-1]));up=len(np.unique(v[direction==1]))
   common=min(origins,pooled)>=22 and min(dn,up)>=2
   obs=[];mem=[]
   for j,name in enumerate(NAMES):
    take=i==j;L,T=old[take,1:3].T;u=v[take];n=len(u)
    positive=int(np.any(r[take]>0));known=int(x[:,j,0].sum())
    counts={};mem.append((old[take],r[take]))
    for b,label in enumerate(('neg','zero','pos')):
     test=T==b-1
     counts[label]=int(test.sum());counts['d'+label]=len(np.unique(u[test]))
     counts['l'+str(b)]=int((L==b).sum())
    sig=hashlib.sha256(x[:,j].astype('i1').tobytes()).hexdigest()
    obs.append(dict(ticker=name,pairs=n,dates=len(np.unique(u)),usable=known,missing=len(now)-known,sha256=sig,**counts,positive=positive,origins=origins,pooled=pooled,down=dn,up=up,active=int(common and positive and known>0),reliable=int(min(counts['dneg'],counts['dpos'])>=2)))
   ready=common and all(o['positive'] for o in obs)
   bank[h,ch]=mem,x,obs,ready
 return bank
def factors(raw,r,x):
 values=np.ones((len(x),6));n=len(r)
 if not n or not (r>0).any():return values,{}
 def avg(a):return sum(float(q) for q in a)/len(a)
 m=avg(r)
 L=raw[:,1];W=(L+raw[:,2])//2
 newL=x[:,1];newW=(x[:,1]+x[:,2])//2
 def parts(t,k):
  return [(sum(float(a) for a in r[t==j])+22*m)/((t==j).sum()+22) if (t==j).any() else m for j in range(k)]
 level=np.array(parts(L,3));last=np.array(parts(W,2))
 base=level[newL]/m;values[:,:4]=base[:,None];values[:,5]=last[newW]/m
 sel=L==1;z=r[sel];total=avg(z) if len(z) else None
 params=dict(n=n,m=m,M0=level[0],M1=level[1],M2=level[2],W0=last[0],W1=last[1])
 for j,(label,states) in enumerate([('T',[-1,1]),('B',[0,1]),('O',[-1,0,1])],2):
  q=raw[sel,j]
  ns=[int((q==k).sum()) for k in states]
  smallest=min([k for k in ns if k] or [0]);w=smallest/(smallest+22)
  params[label+'w']=w
  mass=[]
  for k,l in zip(states,ns):
   u=avg(z[q==k]) if l else None
   params[label+str(k)+'n']=l;params[label+str(k)+'r']=u
   eta=1+w*(u-total)/total if total and l and len(np.unique(q))>1 else 1.
   assert eta>0 and eta>=1-w-1.e-14
   mass.append(l*eta)
   hit=(newL==1)&(x[:,j]==k)
   values[hit,j-1]*=eta
   if j==2:values[hit,4]=eta
  np.testing.assert_allclose(fsum(mass),len(z),atol=1.e-11,rtol=1.e-11)
 values[x[:,0]==0]=1.
 assert (values>0).all()
 return values,params
def issue(inp,bank,meta,save):
 out=[]
 for ch in CH:
  mem,x,_,ready=bank[meta['h'],ch]
  fac=np.ones((*x.shape[:2],6))
  if ready:
   for j,name in enumerate(NAMES):
    fac[:,j],row=factors(*mem[j],x[:,j])
    save.append(dict(**meta,channel=ch,ticker=name,**row))
  out.append(inp[:,:,[1]]*fac)
 return np.concatenate([inp]+out,axis=-1)

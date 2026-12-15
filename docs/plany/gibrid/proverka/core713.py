from core712 import *
FAM={'S':'SC','V':'VU','A':'AD'}
RULES='B XP T P OR'.split()+[ch+v for ch in CH for v in 'CUTDLJ']
def ratio(ax,h,xp,keys):
 a,i,v,x,z=keys
 assert xp.shape[1]==17
 select=(x<2)&(z<2)
 a,i,v,x,z=[u[select] for u in keys]
 y=np.zeros(len(v))
 for j,(d,c) in enumerate(ax):
  ok=i==j
  pos=d.searchsorted(v[ok])
  np.testing.assert_equal(d[pos],v[ok]);assert (pos>=h).all()
  y[ok]=c[pos]
 r=y/xp[a,i]
 assert np.isfinite(r).all() and (r>=0).all()
 return a,i,v,x,z,r
def coverage(data,current):
 a,i,v,x,z,r=data
 ns,nv=(len(np.unique(t)) for t in (a,v))
 margins={k+str(j):len(np.unique(v[t==j])) for k,t in [('x',x),('z',z)] for j in (0,1)}
 pool=dict(origins=ns,pooled=nv,**margins)
 ok=min(ns,nv)>=22 and min(margins.values())>=2
 rows=[]
 for t,name in enumerate(NAMES):
  sub=i==t
  m=np.bincount(x[sub]*2+z[sub],minlength=4).reshape(2,2)
  n=sub.sum();d=len(np.unique(v[sub]));u=sub&(r>4)
  assert d==n
  cells={f'c{k}{l}':m[k,l] for k,l in np.ndindex(2,2)}
  local=bool(n and (r[sub]>0).any())
  ok=ok and local
  rows.append(dict(ticker=name,pairs=n,dates=d,n0=m[0].sum(),n1=m[1].sum(),z0=m[:,0].sum(),z1=m[:,1].sum(),**cells,excess=u.sum(),distinct=len(np.unique(v[u])),positive=int(local),usable=(current[:,t]!=2).sum()))
 # Current coverage is tested separately by count_rows on the whole block.
 return rows,pool,int(ok)
def average(values):
 assert len(values)
 return sum(float(x) for x in values)/len(values)
def factors(x,z,r):
 n=len(r);f=np.ones((3,6));stats=[]
 if not n or not (r>0).any():return f,stats
 c=np.minimum(r,4.);u=np.maximum(r-4.,0.)
 m,q=average(r),average(z)
 gamma=n/(n+22)
 def split(v):return np.array([average(v[z==j]) if (z==j).any() else average(v) for j in (0,1)])
 C=split(c);U=split(u)
 np.testing.assert_allclose((C+U)@[1-q,q],m,atol=1.e-11,rtol=1.e-11)
 for k in (0,1):
  sel=x==k
  count=int(sel.sum())
  lm=count/(count+22)
  qx=average(z[sel]) if count else q
  rx=average(r[sel]) if count else m
  a=lm*gamma*(qx-q)*(C[1]-C[0])/m
  b=lm*gamma*(qx-q)*(U[1]-U[0])/m
  d=lm*gamma*(rx-m)/m
  residual=d-a-b
  direct=lm*gamma*average(r[sel]-(C+U)[z[sel]])/m if count else 0
  np.testing.assert_allclose(residual,direct,atol=1.e-11,rtol=1.e-11)
  f[k]=[1+a,1+b,1+a+b,1+d,m*(1+a+b),m*(1+d)]
  np.testing.assert_allclose(f[k,2],(1-lm*gamma)+lm*gamma*((1-qx)*(C[0]+U[0])+qx*(C[1]+U[1]))/m,atol=1.e-11,rtol=1.e-11)
  stats.append(dict(x=k,N=n,nx=count,m=m,q=q,qx=qx,gamma=gamma,lam=lm,c0=C[0],c1=C[1],u0=U[0],u1=U[1],rx=rx,a=a,b=b,d=d,residual=residual))
 assert (f>0).all() and np.isfinite(f).all()
 return f,stats
def schedule(ax,s,c,now,archive):
 clipped,X=([(d[d<c],y[d<c]) for d,y in ax],present(ax,now))
 prior=s[s<c]
 batches={}
 for h,ch,key in pack(clipped,prior,c):
  x=X[:,:,CH.index(ch)+1]
  assert archive[h].shape==(len(prior),17)
  data=ratio(clipped,h,archive[h],key)
  batches[h,ch]=(data,x,coverage(data,x))
 return batches
def issue(inp,bank,meta,save):
 out=[]
 for ch in CH:
  (orig,ids,v,x,z,r),current,(_,_,active)=bank[meta['h'],ch]
  fac=np.ones((*current.shape,6))
  if active:
   for i,name in enumerate(NAMES):
    select=ids==i;F,lines=factors(x[select],z[select],r[select])
    assert len(lines)==2
    fac[:,i]=F[current[:,i]]
    for row in lines:save.append(dict(**meta,channel=ch,ticker=name,**row))
  out.append(inp[:,:,[1]]*fac)
 return np.concatenate([inp]+out,axis=-1)

from core718 import *
FAM={k:k+'T' for k in CH}
RULES='B XP T P OR'.split()+[ch+v for ch in CH for v in 'CFTDLJ']
def coverage(data,current):
 a,i,v,x,z,r=data
 ns,nv=(len(np.unique(t)) for t in (a,v))
 margins={f'x{j}':len(np.unique(v[x==j])) for j in (0,1)}
 margins.update({f'c{j}':len(np.unique(v[z[:,j]>0])) for j in range(4)})
 pool=dict(origins=ns,pooled=nv,**margins)
 ok=min(ns,nv)>=22 and min(margins.values())>=2
 rows=[]
 for t,name in enumerate(NAMES):
  sub=i==t
  n=int(sub.sum());positive=int((r[sub]>0).sum())
  assert len(np.unique(v[sub]))==n
  ok=ok and positive>0
  local={f'dates{j}':int((z[sub,j]>0).sum()) for j in range(5)}
  rows.append(dict(ticker=name,pairs=n,n0=int((x[sub]==0).sum()),n1=int((x[sub]==1).sum()),**local,positive=positive,usable=(current[:,t]!=2).sum()))
 return rows,pool,int(ok)
def schedule(ax,s,c,now,archive):
 clipped=[(d[d<c],y[d<c]) for d,y in ax]
 prior=s[s<c]
 X,R,M=morning(clipped,prior)
 current=present(ax,now)
 batches={}
 for h,pos,i,v,mask,fields,old,new in label_times(clipped,prior,c):
  assert archive[h].shape==(len(prior),17)
  keep=np.arange(17)[None,:]!=i[:,None]
  r,p,q,m=(a[keep].reshape(len(i),16) for a in [R[pos],old,new,M[pos]])
  C=classify(r,p,q,m)
  y=np.zeros(len(v))
  for j,(d,u) in enumerate(clipped):
   who=i==j
   y[who]=u[d.searchsorted(v[who])]
  ratios=y/archive[h][pos,i]
  assert np.isfinite(ratios).all() and (ratios>=0).all()
  for k,ch in enumerate(CH):
   x=X[pos,i,k];u=current[:,:,k+1]
   z=np.stack([(C[:,:,k]==j).mean(1) if len(i) else np.empty(0) for j in range(5)],1)
   ok=(x<2)&(z[:,4]<1)
   data=tuple(t[ok] for t in (pos,i,v,x,z,ratios))
   batches[h,ch]=(data,u,coverage(data,u))
 return batches
def total(t):return np.cumsum(t,axis=0)[-1]
def factors(x,z,r):
 n=len(r);f=np.ones((3,6));stats=[]
 if not n or not (r>0).any():return f,stats
 assert (z.sum(1)==1.).all() and (z>=0).all()
 m=total(r)/n;gamma=n/(n+22)
 mass=total(z);vr=total(z*r[:,None]);pi=mass/n
 mu=np.divide(vr,mass,out=np.full(5,m),where=mass>0)
 coarse=mu.copy();scale=mass[1]+mass[2]
 coarse[1:3]=(vr[1]+vr[2])/scale if scale else m
 K=min(mass[1:3]);eta=K/(1+K)
 np.testing.assert_allclose([(pi*mu).sum(),(pi*coarse).sum()],m,atol=1.e-11,rtol=1.e-11)
 for k in (0,1):
  sel=x==k;nx=int(sel.sum());lam=nx/(nx+22);L=lam*gamma
  px=total(z[sel])/nx if nx else pi
  mx=total(r[sel])/nx if nx else m
  C,F,D=[1+L*(u-m)/m for u in [(px*coarse).sum(),(px*mu).sum(),mx]]
  T=C+eta*(F-C)
  one=L*(px[2]*pi[1]-px[1]*pi[2])*(mu[2]-mu[1])/(m*(pi[1]+pi[2])) if scale else 0
  two=L*total(r[sel]-(z[sel]*mu).sum(1))/nx/m if nx else 0
  np.testing.assert_allclose([F-C,D-F],[one,two],atol=1e-11,rtol=1e-11)
  f[k]=[C,F,T,D,m*T,m*D]
  fields={a+str(j):b[j] for a,b in [('pi',pi),('pix',px),('mu',mu)] for j in range(5)}
  stats.append(dict(x=k,N=n,nx=nx,m=m,rx=mx,gamma=gamma,lam=lam,K=K,eta=eta,**fields,mu12=coarse[1],C=C,F=F,T=T,D=D,fc=F-C,df=D-F))
 assert (f>0).all() and np.isfinite(f).all()
 return f,stats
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

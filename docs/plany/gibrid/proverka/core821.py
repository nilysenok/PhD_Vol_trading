from core820 import *
methods='DAPMR'
def protected(g,dates):
 d=g.sum(0);sgn=np.sign(d)
 groups=np.unique(dates,return_inverse=True)[1]
 sums=np.zeros((groups.max()+1,3))
 np.add.at(sums,groups,g)
 return sgn*np.maximum(0,abs(d)-(sgn*sums).max(0))
def others(ds,ts,r):
 pairs=np.column_stack((ds.astype(int),ts.astype(int)))
 _,idx,count=np.unique(pairs,axis=0,return_inverse=True,return_counts=True)
 idx=idx.ravel()
 n=count[idx]-1
 total=np.bincount(idx,weights=r)
 return np.where(n>=9,(total[idx]-r)/np.maximum(1,n),1.),n>=9
def estimate(ds,ts,i,x,r,active):
 assert np.isfinite(r).all() and (r>0).all() and (abs(x)<=1+1e-12).all()
 gradient=np.zeros((17,3));beta=np.zeros((17,5,3));curv=np.zeros(17);common=np.zeros(17,int)
 if active.any():
  take=active[i]
  m,available=others(ds[take],ts[take],r[take])
  for k in np.flatnonzero(active):
   t=i==k
   assert len(set(ds[t]))==len(set(ts[t]))==t.sum()
   common[k]=sum(available[i[take]==k])
   g=x[t]*(r[t,None]-1)
   d=gradient[k]=g.sum(0)
   u=protected(g,ts[t])
   b=(x[t]*(r[t,None]-m[i[take]==k,None])).sum(0)
   h=curv[k]=22+np.exp(.5)*np.sum(r[t]*np.sum(x[t]*x[t],axis=1))
   for j,w in zip([0,2,4],[d,u,b]):beta[k,j]=w/max(h,2*sum(abs(w)))
  a=beta[active,0].mean(0)
  beta[active,1]=a
  for k in np.flatnonzero(active):
   beta[k,3]=beta[active&(np.arange(17)!=k),0].mean(0)
   np.testing.assert_allclose(beta[k,3]*(sum(active)-1),a*sum(active)-beta[k,0],atol=1.e-14)
 assert np.all(abs(beta).sum(2)<=.5+1e-11)
 return common,curv,gradient,beta
def bound(x,r,h,d,b,rule):
 u=np.einsum('ij,j->i',x,b)
 assert (abs(u)<=.5+1e-11).all()
 price=r*np.expm1(-u)+u
 penalty=np.sum(b*b)
 delta=fsum(price)+11*penalty
 high=-sum(d*b)+.5*h*penalty
 assert delta<=high+1e-10*max(1.,abs(high))
 if rule in 'DP':assert high<=1e-10
 if rule=='P':assert np.max(delta-price)<=1.e-10
 return delta,high

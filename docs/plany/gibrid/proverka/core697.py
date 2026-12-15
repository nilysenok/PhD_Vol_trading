from core696 import panel,state,eps,H,NAMES,np
def quarters(axis,year):
 info,s,k,v=panel(axis,year)
 assert not info['split']
 u=s[k];rows=[]
 ix=(u.astype('datetime64[M]').astype(int)%12)//3
 for q in range(4):
  mask=ix==q
  assert mask.sum()>=2
  for j,h in enumerate(H):
   d=v[mask,:,j]
   assert (d==d[:,:1]).all() and (d[-1]==d.max()).all()
   rows.append(dict(quarter=f'{year}Q{q+1}',h=h,n=mask.sum(),last=str(u[mask][-1]),vmax=str(d.max())))
 return rows,ix
def eq(x,y):
 assert np.isfinite(x).all() and np.isfinite(y).all()
 np.testing.assert_allclose(x,y,atol=1.e-11,rtol=0)
def margin(r,z):
 assert r.shape==z.shape and np.isfinite(r).all() and np.min(r)>=0
 eq(z.mean(1),0)
 m=r.mean(axis=0);a=r.mean(axis=1,keepdims=True)
 mu=m.mean()
 s=r-m
 v=s-s.mean(1,keepdims=True)
 if mu:
  fitted=a*(m/mu);res=r-fitted
  eq(fitted.mean(0),m);eq(fitted.mean(1,keepdims=True),a)
  assert (fitted[:,m==0]==0).all() and (fitted[a[:,0]==0]==0).all()
 else:res=r.copy()
 eq(s.sum(0),0)
 for y in (v,res):
  eq(y.sum(0),0);eq(y.sum(1),0)
 g=np.einsum('ktn,tn->kn',np.array([r-1,s,v,res]),z)/len(r)
 G=g.mean(1)
 b=-((a-mu)*z).mean(0)
 eq(g[2]-g[1],b);eq(G[2],G[1])
 if mu:
  f=m/mu
  eq(g[3]-g[1],f*b)
  eq(G[3]-G[1],((f-1)*b).mean())
  bound=np.sqrt(np.mean((f-1)**2)*np.mean(b**2))
 else:
  eq(g[1:],0);bound=0.
 assert abs(G[3]-G[1])<=bound+1e-11
 return m,mu,np.column_stack((g,G)),bound
def interval(data):
 lo=data.min(0);hi=data.max(0)
 val=np.where(lo>eps,lo,np.where(hi< -eps,hi,0.))
 assert np.sign(val[1,-1])==np.sign(val[2,-1])
 eq(val[1,-1],val[2,-1])
 summary={}
 for j,c in enumerate('DSVA'):
  x=val[j,:-1]
  summary[c]=np.count_nonzero(x)
  summary['G'+c]=int(np.sign(val[j,-1]))
  if j:
   a=val[j-1,:-1]
   summary[c+'new']=int(np.sum((x!=0)&(a==0)))
   summary[c+'lost']=int(np.sum((x==0)&(a!=0)))
   summary[c+'rev']=int(np.sum((x*a)<0))
   assert summary[c]-summary['DSVA'[j-1]]==summary[c+'new']-summary[c+'lost']
 return lo,hi,val,summary

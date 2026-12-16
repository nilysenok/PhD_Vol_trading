from core805 import np,fsum,NAMES,shifts
signals='AUCILVWT'
rules=['B','XP','T','P','OR']+[z+k+'_'+f for z in signals for k in 'RFD' for f in 'BX']
def center(z):
 assert np.isfinite(z).all() and (z>0).all() and len(z)
 return fsum(z/(1+z))/fsum(1/(1+z))
def roots(z,targets):
 assert np.isfinite(z).all() and (z>0).all() and len(z)
 assert np.isfinite(targets).all() and (targets>0).all()
 l=targets/z.max();r=targets/z.min()
 for _ in range(64):
  a=(l+r)*.5
  pos=(1/(1+z[None,:]*a[:,None])).mean(1)>1/(1+targets)
  l=np.where(pos,a,l);r=np.where(pos,r,a)
 return (l+r)*.5
def norm(a):
 return np.divide(a,a.sum(1,keepdims=True),out=np.zeros_like(a),where=a.sum(1,keepdims=True)>0)
def network(v,active):
 out=np.zeros((17,17,6))
 if not active:return out
 mask=np.isfinite(v)
 z=[u[k] for u,k in zip(v.T,mask.T)]
 H=np.array([center(t) for t in z])
 own=np.zeros_like(v)
 for j,t in enumerate(z):
  x=np.maximum(t-H[j],0.)**2/(1+t)
  own[mask[:,j],j]=norm(x[None,:])[0]
 for j,t in enumerate(z):
  a=roots(t,H);a[j]=1.
  u=a[:,None]*t
  h=(u/(1+u)).sum(1)/(1/(1+u)).sum(1)
  assert (abs(h-H)<=1e-11*np.maximum(1,H)).all()
  lo=np.minimum(u-H[:,None],0)**2/(1+u)
  hi=np.maximum(u-H[:,None],0)**2/(1+u)
  L=lo.mean(1);U=hi.mean(1)
  np.testing.assert_allclose(H+L+U,a*t.mean(),rtol=1.e-12,atol=1.e-12)
  mass=norm(hi);p=own[mask[:,j]].T
  match=np.sqrt(p*mass).sum(1)
  shift=np.sqrt(p*np.roll(mass,1,axis=1)).sum(1)
  out[:,j]=np.stack([mask[mask[:,j]].sum(0),a,L,U,match,shift],axis=1)
 assert np.isfinite(out).all() and (out[:,:,1]>0).all() and (out[:,:,4:]<=1+1e-12).all()
 return out
def fit(net,vals,enabled):
 if not enabled:return np.ones((17,8))
 own=net[np.arange(17),np.arange(17)]
 m=np.zeros((17,8))
 for i,z in enumerate(vals.T):
  z=z[np.isfinite(z)];h=center(z);n=len(z)
  l,u=own[i,2:4];other=np.delete(net[i],i,0)
  L,U=other[:,2:4].mean(0)
  low,up=np.delete(own,i,0)[:,2:4].mean(0)
  weights=1+other[:,4:6]
  C,T=np.average(other[:,2:4].sum(1)[:,None]*np.ones((1,2)),weights=weights,axis=0)
  m[i]=(22+n*(h+np.array([L+u,l+U,C,l+u,low+u,l+up,L+U,T])))/(22+n)
  assert abs(m[i,3]-(22+fsum(z))/(22+n))<1e-11*max(1,m[i,3])
 np.testing.assert_allclose(m[:,:2].sum(1)-m[:,3],m[:,6],rtol=1.e-12,atol=1.e-12)
 assert (m>0).all()
 return m

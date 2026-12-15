from core742 import morning,paths,factors,NAMES,H,np,pd,fsum
rules=['U','FT','FJ','DT','DJ','WT','WJ']
def predictors(m):
 x=np.full(m.shape[:2]+(3,),np.nan)
 ready=m[:,:,0]>0
 z=factors(m[ready])
 x[ready]=np.column_stack([-z['F'],z['D'],z['W']])
 return x
def form(s,h,X,t,i,v,a,q):
 j=s.searchsorted(t)
 E=22*q[:,None,:]>2*a[:,[1,0],None]
 assert E.shape==(len(v),2,h+1)
 assert (s[j]==t).all() and (t<v).all() and (v<=s[-1]).all()
 return (t,i,v,X[j,i],E.astype('i8'))
def past(bank,cut):
 t,i,v,x,e=map(np.concatenate,zip(*bank))
 if not np.all(v<cut):raise ValueError('future')
 return t,i,v,x,e
def status(data,col):
 t,i,v,x,e=data
 sel=np.isfinite(x[:,col]) if col is not None else np.ones(len(i),bool)
 a=t[sel];b=i[sel]
 return dict(days=len(np.unique(a)),n=len(a),names=len(np.unique(b)),last=str(v[sel].max()) if len(a) else '')
def centre(data,mode):
 t,i,v,x,E=data
 m=E[:,mode,-2:].sum(1)*.5
 M=m.mean() if len(m) else .5
 n=np.bincount(i,minlength=17)
 return np.where(n>0,(np.bincount(i,weights=m,minlength=17)+22*M)/(n+22),M)
def slope(data,mode,j,kind):
 t,i,v,x,E=data
 ok=np.isfinite(x[:,j])
 a=x[ok,j]
 q=E[ok,mode]
 days,rev,n=np.unique(t[ok],return_inverse=True,return_counts=True)
 if len(days)<22 or len(np.unique(i[ok]))<17:return 0.
 if kind=='T':
  assert q.shape[1]==23
  z=(23*q[:,-2:].sum(1)-2*q.sum(1))/(46*21)
  assert abs(z).max()<=1/23
 else:
  z=.5*(q[:,-1]-q[:,-2])
 return fsum(a*z/n[rev])/(22+fsum(a*a/n[rev]))
def predict(p,x,theta):
 a=np.minimum(p,1.-p)
 proposal=np.where(np.isfinite(x),x,0.)*theta
 d=np.clip(proposal,-a,a)
 f=np.stack([p-d,p+d],axis=2)
 assert f.min()>=0 and f.max()<=1
 np.testing.assert_allclose(f.mean(2),np.broadcast_to(p,d.shape),rtol=0.,atol=2.e-16)
 return f,d,int((abs(proposal)>a).sum())
def stats(s,v,e,p,f,d):
 if not len(s):return {}
 days,ix,n=np.unique(s,return_inverse=True,return_counts=True)
 w=1/n[ix]/len(days)
 gone,j=np.unique(v,return_inverse=True)
 l=(e-f)**2
 prev=(e-p[:,None])**2
 delta=prev-l
 lin=2*d*(e[:,1]-e[:,0]);cost=2*d*d
 g=lin-cost
 np.testing.assert_allclose(delta.sum(1),g,rtol=0.,atol=1.e-14)
 np.testing.assert_allclose(delta[:,1],2*d*(e[:,1]-p)-d*d,rtol=0.,atol=1.e-14)
 def flip(a):
  L=fsum(w*a)
  other=L-np.bincount(j,weights=w*a)
  return int(((np.sign(other)!=np.sign(L))&(abs(L)>1.e-12)&(abs(other)>1.e-12)).sum())
 return dict(n=len(s),days=len(days),end=fsum(w*l[:,1]),pair=fsum(w*l.sum(1)),linear=fsum(w*lin),cost=fsum(w*cost),same=fsum(w*cost*(e[:,1]==e[:,0])),gain=fsum(w*g),gend=fsum(w*delta[:,1]),flip=flip(g),flipend=flip(delta[:,1]),nonzero=int((d!=0).sum()))

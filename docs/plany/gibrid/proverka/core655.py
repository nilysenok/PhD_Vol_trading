"""K658. Leave-one-name-out moment trees and measurement of support."""
from core650 import *
P0=np.array([.5,1.,.5])
def states(days,jump,xp):
 dt=np.unique(np.concatenate([d for d,v,j in jump]))
 cut=dt.searchsorted(days)-1
 assert (cut>=0).all()
 d=dt[cut]
 z=np.full((len(days),17),-1)
 for i,(ds,y,j) in enumerate(jump):
  ix=ds.searchsorted(d).clip(max=len(ds)-1)
  valid=(ds[ix]==d)&(y[ix]>0)&(j[ix]>=0)&(j[ix]<=y[ix])&np.isfinite(y[ix])&(d!=BAD)
  x=2*(j[ix]>0)+((y[ix]-j[ix])>xp[:,i])
  z[valid,i]=x[valid]
 z[(z<0).any(1)]=-1
 return d,z
def check(days,jump,xp):
 d,z=states(days,jump,xp)
 for n in (1,len(days)):
  limited=[(ds[ds<days[n-1]],y[ds<days[n-1]],j[ds<days[n-1]]) for ds,y,j in jump]
  dy,zy=states(days[:n],limited,xp[:n])
  np.testing.assert_array_equal(d[:n],dy)
  np.testing.assert_array_equal(z[:n],zy)
 return d,z
def records(days,jump,z,h,F):
 out=[]
 for i,(ds,y,j) in enumerate(jump):
  ok=np.where((ds>=days[0])&(ds<=days[-1]))[0]
  start=ok[:-h];end=ok[h:]
  s=ds[start];v=ds[end];a=days.searchsorted(s)
  assert (ds[start+h]==v).all() and (s==days[a]).all()
  use=(z[a,i]>=0)&(y[end]>=0)&(j[end]>=0)&(j[end]<=y[end])&np.isfinite(y[end])
  if NAMES[i]=='IRAO':use&=v!=BAD
  t=end[use];u=a[use]
  Y=y[t];J=j[t]
  vals=np.column_stack([np.ones(len(t)),(J>0).astype(float),J/F[u,i],(Y-J)/F[u,i]])
  out.append((days[u],ds[t],np.full(len(t),i),z[u,i],z[u,(i+1)%17],vals))
 return tuple(map(np.concatenate,zip(*out)))
def update(base,mass,k=22):
 p,a,c=np.moveaxis(np.broadcast_to(base,mass.shape[:-1]+(3,)),-1,0)
 n,l,t,u=np.moveaxis(mass,-1,0)
 assert ((n>=l)&(l>=0)&(t>=0)&(u>=0)).all()
 prob=np.where(n>0,(l+k*p)/(n+k),p)
 mark=np.where(l>0,(t+k*p*a)/(l+k*p),a)
 back=np.where(n>0,(u+k*c)/(n+k),c)
 np.testing.assert_allclose(prob*mark,(t+k*p*a)/(n+k),atol=1.e-12,rtol=1.e-12)
 np.testing.assert_allclose(prob*mark+back,(t+u+k*(p*a+c))/(n+k),atol=1.e-12,rtol=1.e-12)
 return np.stack((prob,mark,back),axis=-1)
def combine(mem,c):
 if mem:s,v,i,z,l,x=map(np.concatenate,zip(*mem))
 else:
  s=v=np.empty(0,dtype='datetime64[D]');i=z=l=np.empty(0,int);x=np.empty((0,4))
 assert (s<v).all() and (v<c).all()
 days=len(np.unique(s));last=str(v.max()) if len(v) else ''
 own=np.zeros((17,5,4));don=np.zeros_like(own)
 np.add.at(own,(i,z),x)
 own[:,-1]=own[:,:4].sum(1)
 for a in range(17):
  use=i!=a
  _,pos,cnt=np.unique(v[use],return_inverse=True,return_counts=True)
  val=x[use]/cnt[pos,None]
  for k in range(4):
   don[a,k]=np.sum(val[z[use]==k],axis=0)
  don[a,-1]=np.sum(val,axis=0)
  assert abs(don[a,-1,0]-len(cnt))<1.e-10
 np.testing.assert_allclose(don[:,-1],don[:,:4].sum(1),atol=1.e-10,rtol=1.e-12)
 n=own[:,-1,0];k=own[:,-1,1]
 info=dict(days=days,minRows=int(min(n)),minStates=int(min((own[:,:4,0]>0).sum(1))),minPos=int(min(k)),minZero=int(min(n-k)))
 info['history']=days>=22 and info['minRows']>=22 and info['minStates']>=2 and min(info['minPos'],info['minZero'])>=1
 root=update(P0,don[:,-1]);G=update(root[:,None,:],don)
 nodes=dict(G=G,R=update(G,own),U=update(P0,own),E=update(P0,own,2))
 np.testing.assert_allclose(nodes['E'][:,:,0],(own[:,:,1]+1)/(own[:,:,0]+2))
 return info,(i,z,l),nodes,root,don,own,last
def rates(nodes,i,z,l):
 change=np.zeros(i.shape+(3,6))
 for col,key in enumerate('RLEGUC'):
  t=nodes['R' if key in 'LC' else key]
  p,a,c=np.moveaxis(t[i,l if key=='L' else z],-1,0)
  p0,a0,c0=np.moveaxis(t[i,-1],-1,0)
  base=c0+p0*a0
  levels=np.stack([c0+p*a0,c0+p0*a,c+p0*a0],-1)
  np.testing.assert_allclose(levels.sum(-1)-2*base+(p-p0)*(a-a0),c+p*a,rtol=1.e-12,atol=1.e-12)
  if key=='C':levels=np.broadcast_to((c+p*a)[...,None],levels.shape)
  change[...,col]=base[...,None]/levels-1
 assert np.isfinite(change).all()
 return change
def issue(path,z,fit):
 ok=z[:,0]>=0
 X=np.zeros((*z.shape,19));X[:,:,18]=ok[:,None]
 clip=np.zeros((17,18),int)
 if fit[0]['history'] and ok.any():
  data=z[ok]
  raw=rates(fit[2],np.broadcast_to(np.arange(17),data.shape),data,np.roll(data,-1,axis=1)).reshape(len(data),17,18)
  clip=(abs(raw)>.5).sum(0)
  X[ok,:,:18]=np.clip(raw,-.5,.5)
 F=np.concatenate([path,path[:,:,1,None]/(1+X[:,:,:18])],axis=-1)
 assert np.isfinite(F).all() and (F>0).all()
 return X,F,clip
def assess(fit,current):
 info,(i,z,l),nodes=fit[:3]
 rates0=np.clip(rates(nodes,i,z,l),-.5,.5)
 out=[]
 for j,t in enumerate('SVA'):
  b=rates0[:,j];diff=b.copy();mins=np.zeros((17,6),int)
  row=dict(signal=t,personal=int(min(current)),**info)
  for a in range(17):
   sel=i==a
   if sel.any():
    diff[sel]-=b[sel].mean(0)
    mins[a]=(np.ptp(b[sel],axis=0)>1.e-12)*sel.sum()
  ok=info['history'] and row['personal']>0
  for k,r in enumerate('RLEGUC'):
   row['min'+r]=int(min(mins[:,k]))
   ok=ok and row['min'+r]>0
   if k:
    distinct=(abs(b[:,k]-b[:,0])>1.e-12).any()
    norms=np.sqrt((diff[:,[0,k]]**2).sum(0))
    cos=abs(fsum(diff[:,k]*diff[:,0]))/norms.prod() if min(norms)>1.e-12 else 1.
    row['different'+r]=distinct;row['cosine'+r]=cos
    ok=ok and distinct and cos<1.-1.e-12
  row['active']=bool(ok);out.append(row)
 return out

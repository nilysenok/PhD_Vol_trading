"""K637. Joint first-response flags and two separately pooled target contributions."""
from core631 import *
RULES='B XP T P OR'.split()+[s+l for s in 'MIB' for l in 'RLEGUC']
def aligned(ds,y,jump,v):
 jd,jy,z=jump
 np.testing.assert_array_equal(ds,jd)
 idx=ds.searchsorted(v)
 np.testing.assert_array_equal(ds[idx],v)
 np.testing.assert_array_equal(y[idx],jy[idx])
 assert np.isfinite(z[idx]).all() and (z[idx]>=0).all() and (z[idx]<=jy[idx]).all()
 return y[idx],z[idx]
def flags(hit,high):
 assert hit.shape==high.shape and hit.shape[1]==17
 out=np.zeros((*hit.shape,6),int)
 other=hit[:,OTHERS].astype(int)
 totals=other.sum(2)
 out[:,:,0]=totals>8
 out[:,:,1]=hit
 out[:,:,2]=high
 out[:,:,3]=np.roll(high,-1,axis=1)
 for i,b in enumerate((other[1:],np.roll(other[1:],-1,axis=2))):
  np.testing.assert_array_equal(b.sum(2),totals[1:])
  out[1:,:,4+i]=16*(other[:-1]*b).sum(2)>totals[:-1]*totals[1:]
 return out
def features(axes,days,issues,issued,jump):
 tri,op,closed,marks=calendar631(axes,days,issues)
 loc=issues.searchsorted(tri[:,0]);assert np.array_equal(issues[loc],tri[:,0])
 y,j=map(np.column_stack,zip(*(aligned(*ax,rows,tri[:,1]) for ax,rows in zip(axes,jump))))
 events=flags(y>issued[1][loc,:,1],2*j>y)
 x=np.zeros((*op.shape,8))
 x[:,:,0]=op;x[:,:,1]=closed
 a,b=np.where(op>=2)
 x[a,b,2:]=events[closed[a,b]+op[a,b]-1,b]
 return x,marks,tri
def labels(axes,days,h,x,path,jump):
 groups=[]
 for i,(ds,y) in enumerate(axes):
  idx=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
  row=days.searchsorted(ds[idx[:-h]])
  valid=(x[row,i,0]>=2)&np.isfinite(y[idx[h:]])&(y[idx[h:]]>=0)
  row=row[valid]
  s=days[row];v=ds[idx[h:][valid]]
  Y,J=aligned(ds,y,jump[i],v)
  F=path[row,i,1]
  assert (F>0).all() and (s<v).all() and (v<=days[-1]).all()
  groups.append((s,v,np.full(len(s),i,int),x[row,i,2:].astype(int),Y,J,F))
 return tuple(map(np.concatenate,zip(*groups)))
def unpack(mem):
 if mem:return tuple(map(np.concatenate,zip(*mem)))
 t=np.array([],dtype='datetime64[D]');z=np.array([])
 return t,t,z.astype(int),np.empty((0,6),int),z,z,z
def pool(prior,obs):
 mass=obs[0]
 val=(22*prior+obs[1:])/(22+mass)
 error=abs(val[0]+val[1]-val[2])
 assert error<=1.e-11+1.e-10*abs(val[2]) and val.min()>=0 and val[2]>0
 return val,error
def solve(mem,c,key,params):
 s,v,i,b,Y,J,F=unpack(mem)
 assert (s<v).all() and (v<c).all() and (Y>=J).all() and (J>=0).all()
 dates,idx,n=np.unique(s,return_counts=True,return_inverse=True)
 w=1/n[idx]
 C=(Y-J)/F;D=J/F;r=Y/F
 np.testing.assert_allclose(C+D,r,atol=1.e-11,rtol=1.e-10)
 base=fsum(w*(C+D));pi=fsum(w*D)/base if base>0 else 0.
 prior=np.array([1-pi,pi,1.])
 freq=np.array([np.mean(2*J[i==t]>Y[i==t]) if (i==t).any() else 0. for t in range(17)])
 group=(freq>np.median(freq)).astype(int)
 coeff={}
 values=np.column_stack([w,w*C,w*D,w*r])
 for a,signal in enumerate('MIB'):
  for rule in 'RLE':
   flag=b[:,2*a+int(rule=='L')] if rule!='E' else np.zeros(len(s))
   for state in range(1+(rule!='E')):
    sums=np.zeros((17,4))
    for j in range(17):
     use=values[(flag==state)&(i==j)]
     sums[j]=[fsum(k) for k in use.T]
    G,eg=pool(prior,sums.sum(0))
    hz=[pool(G,sums[group==g].sum(0)) for g in range(2)]
    out=np.empty((17,6))
    for j in range(17):
     H0,eh=hz[group[j]]
     U,eu=pool(H0,sums[j])
     low,high={'M':(U,G),'I':(G,U),'B':(U,H0)}[signal]
     z=low[0]+high[1]
     out[j]=[z,z,z,sum(G[:2]),sum(U[:2]),high[0]+low[1]]
     assert z>0 and (out[j]>0).all()
     params.append(dict(**key,ticker=NAMES[j],channel=signal,model=rule,z=state,N=len(dates),last=str(v.max()) if len(v) else '',pi=pi,freq=freq[j],group=group[j],mg=sums[:,0].sum(),mh=sums[group==group[j],0].sum(),mu=sums[j,0],gc=G[0],gd=G[1],hc=H0[0],hd=H0[1],uc=U[0],ud=U[1],err=max(eg,eh,eu)))
    coeff[signal+rule,state]=out
 return len(dates),coeff
def predict(path,X,fitted):
 N,co=fitted
 pieces=[path]
 for idx,signal in enumerate('MIB'):
  raw=np.where(X[:,:,2+2*idx,None]>0,co[signal+'R',1],co[signal+'R',0])
  raw[:,:,1]=np.where(X[:,:,3+2*idx]>0,co[signal+'L',1][:,1],co[signal+'L',0][:,1])
  raw[:,:,2]=co[signal+'E',0][:,2]
  pieces.append(path[:,:,1,None]*np.where((N>=22)&(X[:,:,0,None]>=2),raw,1.))
 out=np.concatenate(pieces,axis=2)
 assert out.shape[-1]==23 and np.isfinite(out).all() and (out>0).all()
 return X,out

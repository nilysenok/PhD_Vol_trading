from core592 import np,NAMES,H,BAD,base
def hinge(b,x):
 assert np.isfinite(b).all() and np.isfinite(x).all() and (b>0).all() and (x>0).all()
 t=np.log1p((x-b)/b)
 h=b*np.divide(t,-np.expm1(-t),out=np.ones_like(t),where=b!=x)
 assert np.isfinite(h).all() and (h>=np.minimum(b,x)*(1-1.e-12)).all() and (h<=np.maximum(b,x)*(1+1.e-12)).all()
 return h
def norm(y,h):return (y-h)/(y+h)
def five(y,h):
 z=norm(y,h)
 J=norm(y.mean(-1),h[...,0])-z.mean(-1)
 assert J.min()>=-1.e-12
 u=z[...,1:-1]
 E=(z[...,0]+z[...,-1])*u.mean(-1)+(u.sum(-1)**2-(u*u).sum(-1))/u.shape[-1]
 S=(z[...,:-1]*z[...,1:]).sum(-1)
 return J,(S-E)/8
def signs(a):
 return np.where(abs(a)<=1.e-12,0,np.sign(a)).astype(np.int64)
def triplet(a):
 s=signs(a)
 bits=1<<np.arange(20)
 return np.stack((s[...,0],(bits*(s[...,1:]>0)).sum(-1),(bits*(s[...,1:]<0)).sum(-1)),axis=-1)
def history20(s,axes):
 dates=np.full((len(s),17,20),-1,dtype=np.int64)
 y=np.zeros_like(dates,dtype=float)
 for i,(ds,r) in enumerate(axes):
  idx=ds.searchsorted(s)[:,None]+np.arange(-20,0)
  rr,cc=np.where(idx>=0);j=idx[rr,cc]
  dates[rr,i,cc]=ds[j].astype(int)
  y[rr,i,cc]=r[j]
 return dates,y
def matrix(d,y,b,x):
 h=hinge(b,x)
 valid=((d!=-1)&(y>0)&np.isfinite(y)).all(-1)
 valid[:,NAMES.index('IRAO')]&=(d[:,NAMES.index('IRAO')]!=int(BAD.astype(int))).all(1)
 pair=valid[:,:,None]&valid[:,None,:]&~np.eye(17,dtype=bool)
 pair&=(d[:,:,None,:]==d[:,None,:,:]).all(-1)
 m=pair.sum(-1)
 common=m>=9
 out=np.zeros((*b.shape,14),dtype='<i8')
 out[...,0]=d[...,-1];out[...,1]=valid.astype(int)+common
 out[...,2]=m;out[...,3]=np.sign(x-b)
 out[...,4]=(abs(np.log(h/x))<.5)&(x!=b)
 if not valid.any():return out
 sel=y[valid].reshape(-1,4,5);threshold=h[valid,None,None]
 J,V=five(sel,threshold)
 U=J[:,-1]-J[:,:3].mean(1);P=V.mean(1)
 uq=[U];pq=[P]
 for k in range(4):
  for j in range(5):
   a,f=five(np.delete(sel[:,k],j,1),threshold[:,0])
   uq.append(U+(a-J[:,k])*(1 if k==3 else -1/3))
   pq.append(P+(f-V[:,k])/4)
 out[valid,5:8]=triplet(np.column_stack(uq))
 out[valid,8:11]=triplet(np.column_stack(pq))
 z=np.zeros_like(y)
 z[valid]=norm(y[valid],h[valid,None])
 contrast=np.einsum('tij,tjl->til',pair,z)/np.maximum(m[...,None],1)-z
 r=contrast[common]
 def delta(a,c):return c.mean(1)-a.mean(1)
 a,c=r[:,:15],r[:,15:]
 M=[delta(a,c)]+[delta(np.delete(a,j,axis=1),c) for j in range(15)]+[delta(a,np.delete(c,j,axis=1)) for j in range(5)]
 out[common,11:]=triplet(np.column_stack(M))
 return out
def stats(v):
 status=v[:,1]
 row=dict(days=len(v),cold=sum(status==0),single=sum(status==1),common=sum(status==2),donors=sum(v[:,2]),equal=sum(v[:,3]==0),reachable=sum(v[:,4]),above=sum(v[:,3]>0))
 flags=[]
 for k,j in zip('UPM',[5,8,11]):
  code,p,n=v[:,j:j+3].T
  allbits=(1<<20)-1
  assert not (p&n).any()
  plus,minus=code>0,code<0
  fields=[plus,minus,plus&(p==allbits),minus&(n==allbits),(plus&(n!=0))|(minus&(p!=0)),(code!=0)&((p|n)!=allbits)]
  row.update({k+s:int(t.sum()) for s,t in zip(('plus','minus','stableP','stableM','flip','lost'),fields)})
  flags.append(sum(status>=(2 if k=='M' else 1))>=22 and plus.any() and minus.any())
 return row,flags

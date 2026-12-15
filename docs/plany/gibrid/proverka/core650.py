"""K653. Integrated first entries and departure-conditioned returns."""
from core648 import *
def controls(A0):
 u,s,w=np.linalg.svd(A0,full_matrices=False)
 ok=(s[0]>1.e-12) and (s[0]-s[1]>1.e-10*s[0])
 A1=s[0]*np.outer(u[:,0],w[0])
 np.fill_diagonal(A1,A0.diagonal())
 q=max(1.,s[0],np.linalg.norm(A1,ord=2))
 A=A0/q;C=A1/q
 assert max(np.linalg.norm(m,ord=2) for m in [A,C])<=1+1e-12
 return A,C,q,ok,s
def estimate(z):
 full=np.isfinite(z).all(1)
 left=np.where(full[:-1]&full[1:])[0]
 X=z[left];Y=z[left+1]
 mean=X.mean(0) if len(X) else np.zeros(17)
 if len(X):
  X=X-mean;Y=Y-Y.mean(0)
 S=np.einsum('ti,tj->ij',X,X)+22*np.eye(17)
 T=np.einsum('ti,tj->ij',Y,X)
 A0=np.linalg.solve(S,T.T).T
 A,C,q,ok,s=controls(A0)
 err=np.max(abs(np.einsum('ij,jk->ik',A,S)-T/q))
 assert err<=1.e-10*(1+np.max(abs(T)))
 return left,mean,A,C,q,bool(ok and len(left)>=22),s,err
def paths(A,n):
 d=len(A);rec=np.arange(d);others=np.where(~np.eye(d,dtype=bool))[1].reshape(d,d-1)
 alpha=np.diag(A)
 idx=rec[:,None],others
 Q=A[others[:,:,None],others[:,None,:]];b=A[idx];c=A.T[idx]
 diag=alpha[others];change=Q.copy()
 ii=np.arange(d-1)
 change[:,ii,ii]=0.
 shifted=np.roll(diag,-1,axis=1)
 altered=np.repeat(b[:,:,None],d-1,axis=2)
 for j in ii:
  other=ii[ii!=j]
  altered[:,other,j]=b[:,np.roll(other,-1)]
 G=np.zeros_like(Q)
 K=np.eye(d);B=np.zeros_like(b)
 comp={key:np.zeros((n+1,d,d)) for key in ['O','P','T','LO','LP','Ext','A']}
 H0=np.zeros((n+1,d));M=np.zeros_like(H0)
 first=np.zeros((n+1,d,d-1));out=np.zeros_like(first)
 O=B.copy();P=B.copy();LO=B.copy();LP=B.copy()
 for m in range(n+1):
  H0[m]=K.diagonal();M[m]=alpha**m;comp['A'][m]=K
  if m:
   O=O*alpha[:,None]+b*diag**(m-1)
   LO=LO*alpha[:,None]+b*shifted**(m-1)
   P=P*alpha[:,None]+np.einsum('ij,ijk->ik',b,G)
   LP=LP*alpha[:,None]+np.einsum('ijk,ijk->ik',altered,G)
   first[m]=b if m==1 else np.einsum('ij,ijk->ik',first[m-1],Q)
   np.testing.assert_allclose(first[m],b*diag**(m-1)+np.einsum('ij,ijk->ik',b,G),atol=1.e-11,rtol=0.)
   out[m]=alpha[:,None]*out[m-1]+first[m-1]*c
   T=np.einsum('mi,mij->ij',H0[m::-1],out[:m+1])
   E=np.einsum('mi,mij->ij',(H0-M)[m::-1],first[:m+1])
   assert abs(T.sum(1)-H0[m]+M[m]).max()<=1.e-10
   assert abs(O+P+E-K[idx]).max()<=1.e-10
   if m<=2:assert not E.any()
   for key,val in [('O',O),('LO',LO),('P',P),('LP',LP),('T',T),('Ext',E)]:comp[key][m][idx]=val
   G=np.einsum('ijk,ikl->ijl',Q,G)+change*diag[:,None,:]**(m-1)
  K=np.einsum('ij,jk->ik',A,K)
 mean={tag:val.mean(0) for tag,val in comp.items()}
 mean.update(memory=M.mean(0),O1=comp['O'][1]/(n+1),P2=comp['P'][2]/(n+1),T2=comp['T'][2]/(n+1))
 mtotal=mean['O']+mean['P']+mean['Ext']+np.diag(mean['memory']+mean['T'].sum(1))
 assert abs(mtotal-mean['A']).max()<=1.e-10
 return mean,comp
def apply(X,A,C,pa,pc):
 z,mask=X
 n=len(z);F=np.zeros((n,17,19));F[:,:,18]=1
 def op(v,t=z):return np.einsum('ij,tj->ti',v,t)
 direct=A.copy();np.fill_diagonal(direct,0.)
 shifted=np.zeros_like(pa['T'])
 for i in range(17):
  others=np.flatnonzero(np.arange(17)!=i)
  shifted[i,others]=np.roll(pa['T'][i,others],1)
 base=(z.sum(1,keepdims=True)-z)/16
 for j,(r,l,g,k) in enumerate([(op(pa['O']),op(pa['LO']),op(direct),op(pc['O'])),(op(pa['P']),op(pa['LP']),op(pa['O']),op(pc['P'])),(z*op(pa['T'],mask),z*op(shifted,mask),z*pa['T'].sum(1),z*op(pc['T'],mask))]):
  F[:,:,cols(j)]=np.stack([r,l,base,g,z,k],axis=2)
 assert np.isfinite(F).all()
 return F
def query(days,axes,h):
 dates=np.unique(np.concatenate([t for t,y in axes]))
 Z=measures(axes,dates)
 c=days[0]
 left,m,A,C,q,ok,s,err=estimate(Z[dates<c])
 enddates=dates[left+1]
 assert (enddates<c).all()
 pa=paths(A,h+1)[0];pc=paths(C,h+1)[0]
 loc=dates.searchsorted(days)-1
 valid=(loc>=0)&ok&np.isfinite(Z[loc]).all(1)
 X=np.zeros((len(days),17,19))
 prev=Z[loc[valid]]
 X[valid]=apply((prev-m,(prev>0).astype(float)),A,C,pa,pc)
 return X,dates[loc],(pa,pc),(enddates,m,A,C,q,ok,s,err),np.where(valid[:,None],(Z[loc]>0).astype(int),0)
def check(days,axes,h):
 a=query(days,axes,h)
 for n in (1,len(days)):
  cut=[(d[d<days[n-1]].copy(),y[d<days[n-1]].copy()) for d,y in axes]
  b=query(days[:n],cut,h)
  for ix in [0,1,4]:np.testing.assert_array_equal(a[ix][:n],b[ix])
  for l,r in zip(a[2],b[2]):
   for key in l:np.testing.assert_array_equal(l[key],r[key])
  for x,y in zip(a[3],b[3]):np.testing.assert_array_equal(x,y)
 return a

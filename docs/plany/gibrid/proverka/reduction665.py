from run665 import *
from core665 import kernels as original
def kernels(P,P0):
 w=original(P,P0)
 for j,B in enumerate((P,P0,P)):
  A=B[::2].copy()
  if j<2:A[0,2:]=0
  W=A[:,::2];response=A[:,1::2]
  dist=np.array([0.,1.])
  for l in range(1,45):
   w[l,j]=(response*dist[:,None]).sum(0).sum()
   dist=(dist[:,None]*W).sum(0)
 return w
def actions(x,p,s,k):
 v=np.eye(4)[x]
 u=np.zeros((len(x),23),order='F');c=np.zeros_like(u)
 for t in range(23):
  u[:,t]=np.sum(v[:,:2]*p[:2,2],axis=1)
  c[:,t]=np.sum(v[:,:2]*p[:2,3],axis=1)
  v=np.sum(v[:,:,None]*p[None,:,:],axis=1)
 r,p0,f,o,K,K0,M,G=k.T.copy()
 rho=r.sum()
 e=c[:,-1]+u[:,-1]
 pool=s[:2,3].sum()/s[:2,2:].sum()
 agg=lambda x,k:np.sum(x[:,::-1]*k[:23],axis=1)
 return np.column_stack((agg(u,r),agg(u,p0*(rho/p0.sum())),agg(u,f*(rho/f.sum())),u[:,-2]*rho,u[:,:-1].sum(1)*(rho/44),u[:,-1],agg(c,K),agg(c,K0),agg(c,M),agg(c,o),agg(c,G),c[:,-1],c[:,-1],e*pool,v[:,3],c[:,0],c[:,-2],e))
raw=read(2016)
raw=raw[raw.date<pd.Timestamp('2015-04-01')]
days=np.unique(raw[raw.date.dt.year==2015].date.to_numpy('datetime64[D]'))
d,x=states(raw,days[-1]);u=d.searchsorted(days)-1;g=x[u];n,p0,m,s=est(x[:u[0]+1])
p=s/(n.sum(2)[:,:,None]+22)
fold=[]
for i,(ds,ys) in enumerate(axis(raw)):
 ids=np.where((ds>=days[0])&(ds<=days[-1]))[0]
 initial=days.searchsorted(ds[ids[:-22]][ys[ids[22:]]>=0])
 observed=g[initial,i];observed=observed[observed>=0]
 v=actions(observed,p[i],s[i],kernels(p[i],p0))
 np.testing.assert_allclose(v,values(m[i],s[i],kernels(m[i],p0),22)[observed,:18],atol=2.e-15,rtol=0.)
 fold.append(v-v.mean(0))
fold=np.concatenate(fold)
auth=pd.read_csv(P/'early_665/support.csv',float_precision='round_trip')
for j,t in enumerate('SVA'):
 for k,mode in enumerate('LEGUC',1):
  a,b=fold[:,j*6],fold[:,j*6+k]
  rho=abs(fsum(a*b))/np.sqrt(sum(a*a)*sum(b*b))
  v=auth[(auth.h==22)&(auth.block=='2015Q2')&(auth.signal==t)]['cosine'+mode].values
  print(t,mode,v[0],rho,abs(rho-v[0]))

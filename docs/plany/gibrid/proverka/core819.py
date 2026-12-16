from core592 import np,BAD,NAMES
from fractions import Fraction
from core796 import fit
O=list(range(13))
sets=dict(O=O,C=O+[13],D=O+[13,15],L=O+[13,17],H=O+[14],V=O+[13,16],W=O+[13,18])
def dot(x,y):return np.mean(x*y,axis=-1)
def lag(x):return x[...,:-1]*x[...,1:]
def design(z,sig,eta,gaps):
 assert z.flags.c_contiguous
 u=z.mean(-1);d=dot(z,z);cube=z*z*z
 v=z-u[...,None]
 w=dot(v,v)/15
 cross=dot(v[:,:-1],v[:,1:])/15
 data=[u,d,cube.mean(-1),u*u,u*u*u,lag(u),dot(z[:,:-1],z[:,1:])]
 outputs=[]
 for q in (sig,eta):
  p=dot(z,q[:,None,:]);k=dot(cube,q[:,None,:])/256
  data.extend([p,k])
  outputs.append([p*p-w,p*p*p-k,lag(p)-cross])
 vals=[np.mean(t,axis=-1) for t in data]+list(gaps)
 for pair in zip(*outputs):vals.extend(np.mean(t,axis=-1) for t in pair)
 out=np.column_stack(vals)
 assert (out[:,13:15]>=-1/15-1e-12).all() and (out[:,13:15]<=14/15+1e-12).all()
 return out
def window(s,axes,i):
 donors=[(d,r) for j,(d,r) in enumerate(axes) if i!=j]
 src=[]
 for j,(d,r) in zip([j for j in range(17) if j!=i],donors):
  valid=np.isfinite(r)&(r>0)
  if NAMES[j]=='IRAO':valid&=d!=BAD
  src.append(d[valid])
 days=src[0]
 for d in src[1:]:days=np.intersect1d(days,d,assume_unique=True)
 ends=days.searchsorted(s);use=np.flatnonzero(ends>=27)
 f=np.zeros((len(s),19));m=np.full((len(s),30),-1,dtype='<i8')
 if not len(use):return f,m
 k=ends[use,None]+np.arange(-27,0)
 y=np.stack([r[d.searchsorted(days)] for d,r in donors],axis=1)[k]
 h=np.rint(y[:,:22]*1e12).astype(np.int64)
 sums=h.sum(1);peaks=h.max(1);good=(sums>0).all(1);use=use[good]
 if not len(use):return f,m
 signs=np.empty((2,len(use),16));ties=[]
 for j,(x,b) in enumerate(zip(peaks[good],sums[good])):
  r=[Fraction(int(x0),int(b0)) for x0,b0 in zip(x,b)]
  order=sorted(range(16),key=r.__getitem__)
  ties.append(int(r[order[7]]==r[order[8]]))
  signs[0,j,order]=[-1]*8+[1]*8
  signs[1,j,order]=[1]*4+[-1]*8+[1]*4
 assert not dot(signs[0],signs[1]).any()
 dates=days[k[good]].astype(int)
 m[use,:27]=dates
 m[use,27:29]=((signs>0)*(1<<np.arange(16))).sum(2).T
 m[use,29]=ties
 y=y[good]
 baseline=y[:,:22].mean(1,keepdims=True)
 z=np.ascontiguousarray((y[:,22:]-baseline)/(y[:,22:]+baseline))
 gaps=[1-1/(s[use].astype(int)-dates[:,-1]),1-4/(dates[:,-1]-dates[:,-5])]
 f[use]=design(z,*signs,gaps)
 return f,m
def build(s,axes):
 pairs=[window(s,axes,j) for j in range(17)]
 return tuple(np.stack(a,axis=1) for a in zip(*pairs))
def normalize(x):
 t=np.ascontiguousarray(x)
 center=t.mean(0);diff=t-center
 scale=np.max(np.abs(diff),axis=0)
 scale[scale<=1e-12]=np.inf
 return diff/scale,center,scale
def assess(i,x):
 ct=np.bincount(i,minlength=17);ids=np.flatnonzero(ct>=22)
 var=np.zeros(19,bool);res=np.zeros(3,int)
 for k in ids:
  z=x[i==k]
  var|=np.ptp(z,axis=0)>1.e-12
  a=normalize(z)[0]
  for l,(j,control) in enumerate(zip((13,15,17),'HVW')):
   t=a[:,sets[control]];v=a[:,j]
   u,s,w=np.linalg.svd(t,full_matrices=False)
   basis=u[:,s>s[0]*1.e-12]
   proj=np.einsum('ij,j->i',basis,np.einsum('ij,i->j',basis,v))
   res[l]+=np.linalg.norm(v-proj)>1.e-10
 return ct,ids,int(sum(var)-sum(var[11:13])),res
def solve(z,rho,mode):
 if mode!='G':return fit(z,rho,mode)
 n,m,k=z.shape
 # Linear part divided by n through n replicated beta and common Hessian
 b=np.zeros(k)
 for it in range(80):
  w=rho*np.exp(-np.einsum('ijk,k->ij',z,b))
  g=np.einsum('ijk,ij->k',z,1-w)/n+22*b
  norm=np.linalg.norm(g)
  if norm<=1e-12:return np.tile(b,(n,1)),norm
  h=np.einsum('ijk,ijl,ij->kl',z,z,w)/n+22*np.eye(k)
  d=-np.linalg.solve(h,g)
  for _ in range(80):
   step=np.einsum('ijk,k->ij',z,d)
   if step.min()>-100 and (norm<1e-7 or (w*np.expm1(-step)+step).sum()/n+11*np.sum(d*(2*b+d))<=0):
    b+=d;break
   d*=.5
  else:raise ArithmeticError('common step')
 raise ArithmeticError('common convergence')

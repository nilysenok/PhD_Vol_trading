from core687 import NAMES,H,np,BAD,labels,outcomes,eq
from core691 import invert
from scipy.linalg import block_diag,solve
RULES=['B','XP','T','P','OR']+[a+b for a in 'SVA' for b in 'RLEGDC']+list('UKJ')
CODES=RULES[5:]
def g(a):return a/(1+abs(a))
def M(a):return (a.sum(axis=1,keepdims=True)-a)/16.
def factors(f,y):
 p,m,b=f.transpose(2,0,1)
 l=(m-b)/b;n=(p-m)/b;e=(y-p)/b;r=y/b-1
 eq(r,l+n+e)
 return np.stack((g(r),g(M(r)),g(M(e)),g(e),-g(l)*g(n),abs(g(l)*g(n)),g(e-M(l+n)),g(e-(l+n))),2)
def past(day,axes,F,cut,queries):
 cal=[d for d,_ in axes]
 _,v,_,f,_=invert(day,cal,cut,F)
 assert len(queries)==0 or queries.max()<=cut
 y=np.stack([a[d.searchsorted(v)] for d,a in axes],axis=1)
 assert (y>=0).all() and np.isfinite(y).all()
 x=np.concatenate([np.zeros((2,17,8)),factors(f,y)])
 age=v.searchsorted(queries,side='left')
 return x[age+1],x[age],age
def design(w,key):
 a,b,_=w
 if key.endswith('E'):a=b
 x=np.zeros((*a.shape[:2],4))
 x[:,:,0]=1
 if key not in ('J','K') and not key.endswith('C'):x[:,:,1:3]=a[:,:,:2]
 if key=='J':x[:,:,3]=a[:,:,3]
 if len(key)==2:x[:,:,3]=a[:,:,2+2*'SVA'.index(key[0])+int(key.endswith('L'))]
 return x
def matrix(w,y,key):
 x=design(w,key)
 a=np.einsum('tni,tnj->nij',x,x);d=np.einsum('tni,tnh->nih',x,y)
 common=not key.endswith('D')
 personal=not key.endswith('G')
 if common and personal:
  m=np.zeros((72,72));m[:4,:4]=a.sum(0)
  m[4:,:4]=a.reshape(-1,4);m[:4,4:]=m[4:,:4].T
  m[4:,4:]=block_diag(*a)
  rhs=np.vstack([d.sum(0),d.reshape(68,3)])
 elif common:m=a.sum(0);rhs=d.sum(0)
 else:m=block_diag(*a);rhs=d.reshape(68,3)
 m+=374*np.eye(len(m))
 z=solve(m,rhs,assume_a='pos')
 error=np.max(abs(np.einsum('ij,jh->ih',m,z)-rhs))/(1+abs(rhs).max())
 assert np.isfinite(z).all() and error<1e-10
 theta=z[:4].T if common else np.zeros((3,4))
 beta=(z[-68:].reshape(17,4,3).transpose(0,2,1) if personal else np.zeros((17,3,4)))+theta
 if common and personal:eq(theta,beta.sum(0)/18)
 return beta,theta,error
def fit(r,w):
 if len(r):assert (w[2]>=2).any()
 return {k:matrix(w,r-1,k) for k in CODES}
def actions(w,beta):
 raw=1+np.stack([np.einsum('tni,nhi->tnh',design(w,k),b) for k,b in zip(CODES,beta)],axis=-1)
 assert np.isfinite(raw).all()
 return np.clip(raw,.5,2.),(raw<.5)|(raw>2)
def issue(xp,w,beta):
 a,c=actions(w,beta)
 y=xp[:,:,:,None]*a
 assert np.isfinite(y).all() and (y>0).all()
 return y,c
def compare_actions(sol,w):
 b=np.stack([sol[k][0] for k in CODES])
 v,_=actions(w,b)
 for ch in 'SVA':
  i=CODES.index(ch+'R')
  for code in [ch+k for k in 'LEGDC']+list('UKJ'):
   j=CODES.index(code)
   d=dict(channel=ch,control=code,maximum=abs(v[:,:,:,i]-v[:,:,:,j]).max(),db=abs(b[i]-b[j]).max())
   assert min(d['maximum'],d['db'])>1e-12,d
   yield d
def take(w,ix):return tuple(z[ix] for z in w)
def trim(axes,d):return [(u[u<d],y[u<d]) for u,y in axes]
def same(w,a):
 for x,y in zip(w,a):np.testing.assert_equal(x,y)
def physical(day,axes,F,cut,queries,w):
 short=past(day[day<cut],trim(axes,cut),F[day<cut],cut,queries)
 same(w,short)
 changed=[(d,np.where(d>=cut,np.nan,y)) for d,y in axes]
 f=F.copy();f[day>=cut]=np.nan
 same(w,past(day,changed,f,cut,queries))
 return short

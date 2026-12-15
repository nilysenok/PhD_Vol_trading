"""K644. Calibrate confidence only on the historical W and mature labels."""
from core640 import *
import core640
BITS=np.array([i.bit_count() if hasattr(i,'bit_count') else bin(i).count('1') for i in range(1<<17)],dtype='uint8')
def encode(w):return (w*(1<<np.arange(17))).sum(1)
def coherence(vals):
 den=len(vals)*fsum(vals*vals)
 return max(0.,fsum(vals))**2/den if den else 0.
def reliability(hist,w,at,mu):
 c=hist[:,[5,10]]
 delta=c-mu[[0,5]]
 rms=np.sqrt((w[:,None]*delta**2).sum(0))
 rms[np.ptp(c,axis=0)==0]=0
 def scale(dx):return np.divide(dx,rms,out=np.zeros_like(dx),where=rms>0)
 std=scale(delta)
 rho=fsum(w*std[:,0]*std[:,1])
 assert abs(rho)<1+1.e-11
 x,y=scale(at[:,[5,10]]-mu[[0,5]]).T
 return 1/(1+(2*x*x-2*rho*x*y+2*y*y)/(4-rho*rho)),1/(1+(x*x+y*y)/2)
def affinity(hist,w,codes,at,keys):
 def share(a):return a[:,4]/(a[:,3]+a[:,4])
 z=share(hist)[None,:];u=share(at)[:,None]
 r=[];e=[]
 for p in range(0,len(at),32):
  idx=slice(p,p+32)
  i=keys[idx,None]
  J=BITS[i&codes]/BITS[i|codes]
  F=np.minimum(at[idx,0:1],hist[:,0])/np.maximum(at[idx,0:1],hist[:,0])
  B=np.sqrt(u[idx]*z)+np.sqrt((1-u[idx])*(1-z))
  r.extend((w*B*J*F).sum(1));e.extend((w*B).sum(1))
 return r,e
def solve(mem,c,key,params,cells):
 hist=[]
 parents,count,mu,gamma=core640.solve(mem,c,key,hist,cells)
 variants={}
 for rule in RULES[5:]:
  rec=dict(parents[rule[0]+'R'],rule=rule)
  variants[rule]=rec;params.append(rec)
 lookup={}
 if mem:
  s,v,x,r,days,X=map(np.concatenate,zip(*mem))
  ds,j,n=np.unique(s,return_counts=True,return_inverse=True)
  W=(X[:,:,2]>0)&(count>0);codes=encode(W)
  pos=days.searchsorted(s);ids=x[:,-1].astype(int)
  w=1/n[j]
  b=np.zeros_like(r)
  row=parents['DR']
  if row['identified']:
   z,_=design(X,count,mu,gamma)
   b=restrict(z['DR']/row['scale']*row['theta'],'R')[pos,ids]
  period=s.astype('datetime64[M]').astype(int)//3
  for i in np.flatnonzero(count):
   idx=ids==i;wt=w[idx];wt=wt/fsum(wt)
   periods=period[idx];g=wt*(1-r[idx])*b[idx]
   q=np.array([fsum(g[periods==l]) for l in np.unique(periods)])
   assert W[pos[idx],i].all()
   lookup[i]=(x[idx],wt,codes[pos[idx]],coherence(q),coherence(g))
 return variants,count,mu,gamma,lookup
def weights(X,W,mu,lookup):
 out={r:np.zeros(W.shape) for r in 'HhAaDd'}
 codes=encode(W)
 for i,(hist,wt,wj,g,d) in lookup.items():
  ok=W[:,i]
  if not ok.any():continue
  at=X[ok,i]
  out['H'][ok,i],out['h'][ok,i]=reliability(hist,wt,at,mu[i])
  out['A'][ok,i],out['a'][ok,i]=affinity(hist,wt,wj,at,codes[ok])
  out['D'][ok,i],out['d'][ok,i]=g,d
 for v in out.values():
  assert np.isfinite(v).all() and v.min()>=-1.e-12 and v.max()<=1+1.e-12
  np.clip(v,0.,1.,out=v)
 return out
def shift(a,W):
 u=np.zeros_like(a)
 for ix,incl in enumerate(W):
  u[ix,incl]=np.roll(a[ix,incl],-1)
 return u
def convert(b,a):
 den=a.sum(1)
 mean=np.divide((b*a).sum(1),den,out=np.zeros_like(den),where=den>0)
 v=a*(b-mean[:,None])
 v[(a>0).sum(1)<2]=0
 assert (abs(v.sum(1))<=1.e-10).all()
 return v
def predict(path,X,fitted,save=False):
 variants,count,mu,gamma,lookup=fitted
 zall,n=design(X,count,mu,gamma)
 W=(X[:,:,2]>0)&(count>0)
 trust=weights(X,W,mu,lookup)
 F=np.empty((*X.shape[:2],len(RULES)))
 F[:,:,:5]=path
 for t in 'HAD':
  row=variants[t+'R']
  ok=row['identified']
  b0=zall[t+'R']/row['scale']*row['theta'] if ok else np.zeros(W.shape)
  b=restrict(b0,'R')
  a=trust[t]
  recipes=(a,shift(a,W),trust[t.lower()],W.astype(float),W-a,W*(a.sum(1)/np.maximum(1,n))[:,None])
  for k,prop in zip('RLEGUC',recipes):
   line=variants[t+k]
   weight=prop if ok else np.zeros(W.shape)
   u=b0 if k=='G' else convert(b,weight)
   v=b if k=='G' else restrict(u,k)
   assert (abs(v.sum(1))<1.e-10).all()
   if save:
    line.update(small=int((n<2).sum()),clipped=int((abs(u)>.5).sum()),reduced=int((abs(u)>.5).any(1).sum()),imbalance=abs(v.sum(1)).max(initial=0.),weight=fsum(weight.ravel()),positive=int((weight>0).sum()),parent2=fsum((b*b).ravel()),final2=fsum((v*v).ravel()))
   F[:,:,RULES.index(t+k)]=path[:,:,1]/(1+v)
 assert np.isfinite(F).all() and (F>0).all() and (F[n<2,:,5:]==path[n<2,:,1:2]).all()
 return X,F

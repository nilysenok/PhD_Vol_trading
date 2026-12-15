"""K624. Independent fix timing and weighted ridge normalization."""
from core619 import *
import io,hashlib,pandas as pd
RULES='B XP T P OR Z A'.split()+[s+l for s in 'VDR' for l in 'UWFRL']
HASH={2016:'009733fee77f6c702b85517f6c076c9afb1e96072b1b4985e193af6146d373be',2018:'bb120ed380f1d7692d05ca4385eff9d6ec7fa21617bd72df07e08837b63a71f1'}
def decode_fx(data,digest,end):
 if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('prefix SHA')
 df=pd.read_csv(io.BytesIO(data),float_precision='round_trip')
 assert df.shape[1]==2,df.columns
 d=df.iloc[:,0].to_numpy(dtype='datetime64[D]');u=df.iloc[:,1].to_numpy(dtype=float)
 assert np.all((d>=np.datetime64('2014-01-01'))&(d<np.datetime64(f'{end+1}-01-01'))) and np.all(d[1:]>d[:-1])
 assert np.isfinite(u).all() and (u>0).all()
 return d,u
def fx(P,y):
 assert y in HASH
 src=P/'g006/checks/s32'/f'usd{y}.csv'
 assert not src.is_symlink()
 return decode_fx(src.read_bytes(),HASH[y],y)
def fix(days,d,u):
 ix=d.searchsorted(days-1)-1
 valid=ix>=3
 valid[valid]&=d[ix[valid]]>=days[valid]-10
 j=ix[valid]
 stamps=np.full(len(days),np.datetime64('NaT'),dtype='datetime64[D]')
 stamps[valid]=d[j]
 x=np.zeros((len(days),7));x[:,0]=valid
 def step(p):return np.log(u[p]/u[p-1])/np.sqrt((d[p]-d[p-1]).astype(int))
 for pos,r in [(1,j),(4,j-1)]:
  a=step(r);b=step(r-1)
  x[valid,pos]=abs(a);x[valid,pos+1]=a
  x[valid,pos+2]=np.where(np.sign(a)==-np.sign(b),np.minimum(abs(a),abs(b)),0.)
 return stamps,np.repeat(x[:,None,:],17,axis=1)
def model(path,fxs):
 b=np.log(path[:,:,2]/path[:,:,1])*fxs[:,:,0]
 return np.concatenate([b[:,:,None],fxs],axis=2)
def spec(x,r):
 b=x[...,0]
 if r in ('Z','A'):return b[...,None]
 j='VDR'.index(r[0])+2+3*(r[1]=='L')
 vals=[b,x[...,j]]
 if r[1] in 'WRL':vals.append(b*x[...,j])
 return np.stack(vals,axis=-1)
def scaled(X,w,norm):
 size=np.ones(X.shape[1])
 if norm:
  size=np.sqrt(np.einsum('ij,ij,i->j',X,X,w)/sum(w)) if len(w) else size*0
 return size
def convert(X,size):return np.divide(X,size,where=size>0,out=np.zeros_like(X))
def solve(mem,c,tag,params):
 if mem:s,v,x,r=map(np.concatenate,zip(*mem))
 else:s=v=np.array([],dtype='datetime64[D]');r=np.zeros(0);x=np.empty((0,8))
 assert (s<v).all() and (v<c).all() and np.isfinite(r).all() and (r>=0).all()
 t,ix,n=np.unique(s,return_inverse=True,return_counts=True)
 active=len(np.unique(s[x[:,1]>0]))
 w=1/n[ix]
 beta={}
 for rule in RULES[5:]:
  a=spec(x,rule)
  size=scaled(a,w,rule=='A' or rule[-1] in 'FRL')
  X=convert(a,size)
  b,rank,grad=optimize(X,r,w,active>=22)
  beta[rule]=(b,size)
  if active>=22:
   y=w*(1-r*np.exp(-np.einsum('ij,j->i',X,b)))
   assert np.linalg.norm([22*q+fsum(y*a0) for q,a0 in zip(b,X.T)])<1.e-9
  params.append(dict(**tag,rule=rule,n=len(r),dates=len(t),active=active,last=str(v.max()) if len(r) else '',grad=grad,**{'b'+str(k):b[k] if k<len(b) else 0. for k in range(3)},**{'s'+str(k):size[k] if k<len(b) else 0. for k in range(3)}))
 return beta
def calibrated(path,x,beta):
 out=[]
 for r in RULES[5:]:
  b,sigma=beta[r]
  X=convert(spec(x,r),sigma)
  out.append(path[:,:,4]*np.exp(np.einsum('tni,i->tn',X,b)))
 F=np.concatenate([path,np.stack(out,axis=-1)],axis=2)
 assert F.shape[-1]==22 and np.isfinite(F).all() and (F>0).all()
 return F

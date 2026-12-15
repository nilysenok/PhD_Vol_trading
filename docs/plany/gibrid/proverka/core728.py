from core592 import np,PHI,step,forecast,NAMES,H,base
from math import fsum,log,sqrt
from scipy.special import log_ndtr,polygamma,wrightomega,roots_legendre,logsumexp
from scipy.optimize import brentq
from functools import lru_cache
RULES='B XP T P OR L1 M1 P1 N1 E1 G1 M2 P2 Z0'.split()
e=7/9
p=1/22
alpha=(sqrt(13)+1)/2;beta=alpha-1
G=brentq(lambda x:polygamma(1,x)-e,.5,5.,xtol=1.e-14)
tau=e-p*(1-p)*log(2)**2
def prior(axes,days,q,v,start):
 n=len(days)
 z=np.zeros((5,17));z[2]=1/22;z[4]=v
 raw=[];idx=[];last=[];date=[];fallback=[]
 for i,(ds,y) in enumerate(axes):
  stop=ds.searchsorted(days)
  initial=np.flatnonzero(y[:stop[0]]>0)[:22]
  j=int(initial[-1]+1) if len(initial)==22 else 0
  assert start[i]==j
  if j:z[0,i]=log(fsum(y[initial])/22)-1/44
  raw.append(y[j:stop[-1]] if j else np.array([]))
  idx.append(stop-j if j else -np.ones(n,int))
  last.append(y[stop-1]);date.append(ds[stop-1])
  fallback.append([base(y[:a])[0] for a in stop] if not j else np.zeros(n))
 stack=np.full((max(map(len,raw)),17),np.nan)
 for i,a in enumerate(raw):stack[:len(a),i]=a
 st=[z]
 for y in stack:st.append(step(st[-1],q,v,y))
 history=np.stack(st)
 k=np.column_stack(idx)
 def select(ix):return history[np.maximum(ix,0),:,np.arange(17)].transpose((2,0,1))
 actual=select(k)
 xp=np.stack([forecast(actual,v,h) for h in H],axis=2)
 xp[k<0]=np.array(fallback).T[k<0,None]
 l,s,a,b,c=select(k-1).copy()
 l-=.5*q;s*=PHI;a+=q;b*=PHI;c*=PHI**2;c+=v*(1-PHI**2)
 y=np.column_stack(last);d=np.column_stack(date)
 V=a+2*b+c
 assert (V>=0).all() and (d<days[:,None]).all()
 r=np.log(np.where(y>0,y,1.))-(l+s-v/2)
 ready=(k>0)&np.isfinite(y)&(y>0)
 C=np.stack([a+b+PHI**(h+1)*(b+c) for h in H],axis=2)
 assert not ((V==0)[:,:,None]&(abs(C)>1.e-12)).any()
 return xp,d,ready,V,r,C,(l,s,a,b,c,v)
def mixture(r,V,sgn):
 delta=sgn*log(2.)
 r0=r+tau/2+np.log1p(p*np.expm1(delta));r1=r0-delta
 var=V+tau
 l0=np.log1p(-p)-.5*r0*r0/var;l1=log(p)-.5*r1*r1/var
 z=np.logaddexp(l0,l1);weight=np.exp(l1-z)
 return z,(-r0+delta*weight)/var, -1/var+weight*(1-weight)*(delta/var)**2,weight
def laplace(r,V):
 sd=np.sqrt(V)
 right=-alpha*r+.5*alpha**2*V+log_ndtr(r/sd-alpha*sd)
 left=beta*r+.5*beta**2*V+log_ndtr(-r/sd-beta*sd)
 z=np.logaddexp(right,left)
 g=np.exp(right-z);u=np.exp(left-z)
 d1=beta*u-alpha*g
 d2=(alpha+beta)**2*g*u-(alpha+beta)*np.exp(-.5*r*r/V-z)/np.sqrt(2*np.pi*V)
 return z,d1,d2
@lru_cache(None)
def nodes(n):
 x,w=roots_legendre(n)
 parts=[]
 for a,b in [(0,.5),(.5,.875),(.875,1.)]:
  u=a+(b-a)*.5*(1+x)
  parts.append((u/(1.-u),w*(b-a)*.5/(1.-u)**2))
 z,wt=[np.concatenate(v) for v in zip(*parts)]
 return np.r_[-z,z],np.log(np.tile(wt,2))
def gamma(r,V,k,n):
 z,lw=nodes(n)
 result=[]
 for start in range(0,len(r),512):
  t=r[start:start+512,None];v=V[start:start+512,None]
  w=wrightomega(t+k*v+np.log(k*v))
  m=k*v-w;sd=np.sqrt(v/(1+w))
  delta=np.minimum(sd*z,100.)
  penalty=0.5*z*z/(1+w)+w/v*(np.expm1(delta)-delta)
  integral=logsumexp(lw-penalty,axis=1)
  result.append(integral+(k*(t+m)-w/v-.5*m*m/v+np.log(sd)).ravel())
 return np.concatenate(result)
def action(r,V,C):
 assert (V>0).all()
 logL=(r+e/2-.5*C)*C/(V+e)
 m,b,c=laplace(r,V)
 logM=laplace(r-C,V)[0]-m
 assert (abs(logM)<=alpha*abs(C)+1.e-11).all()
 a,d,f,weight=mixture(r,V,1)
 logP=mixture(r-C,V,1)[0]-a
 logN=mixture(r-C,V,-1)[0]-mixture(r,V,-1)[0]
 gamma_res=[];err=[]
 for k in (1.,G):
  g=[]
  for n in (32,56):
   g.append(gamma(r-C,V,k,n)-gamma(r,V,k,n))
  err.append(np.max(abs(g[0]-g[1]),initial=0.))
  assert err[-1]<=1.e-9,err
  gamma_res.append(g[1])
 result=np.column_stack((logL,logM,logP,logN,*gamma_res,C*(.5*C*c-b),C*(.5*C*f-d),np.zeros(len(C))))
 assert np.isfinite(result).all()
 return result,weight,err
def one(data,h):
 xp,d,ready,V,r,C,state=data
 j=H.index(h);p0=PHI**(h+1)
 l,s,a,b,c,v=state
 z=l+s*p0+.5*(a+2*p0*b+(c-v)*p0*p0)
 out=np.repeat(xp[:,:,j,None],9,axis=2)
 out[ready]=np.exp(z[ready,None])
 use=ready&(V>0)
 y=np.zeros_like(out);w=np.zeros_like(z);err=[0.,0.]
 if use.any():
  y[use],w[use],err=action(r[use],V[use],C[:,:,j][use])
  out[use]=np.exp(z[use,None]+y[use])
 assert np.isfinite(out).all() and (out>0).all()
 return out,y,w,err

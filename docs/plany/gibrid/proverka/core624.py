"""K627. Directional graphs on completed sessions only."""
from core619 import *
import pandas as pd
RULES='B XP T P OR A G'.split()+[s+l for s in 'LJC' for l in 'RCEK']
DONORS=np.array([[j for j in range(17) if i!=j] for i in range(17)])
def states(raw):
 p=raw.pivot(index='date',columns='ticker',values=['rv','jump'])
 days=p.index.to_numpy(dtype='datetime64[D]')
 rv=p.rv[list(NAMES)].to_numpy(float)
 jump=p.jump[list(NAMES)].to_numpy(float)
 allnames=raw.groupby('date').size().reindex(p.index).to_numpy()==17
 good=(days!=np.datetime64('2015-01-20'))&np.all(np.isfinite(rv)&(rv>0),axis=1)
 ok=good&np.r_[False,good[:-1]]&np.all(np.isfinite(jump),axis=1)
 i=np.flatnonzero(ok)
 u=np.zeros_like(rv);j=np.zeros_like(rv)
 u[i]=(rv[i]-rv[i-1])/(rv[i]+rv[i-1]);j[i]=jump[i]/rv[i]
 return days,allnames,ok,u,j
def graph(data,c,h):
 d,allnames,ok,U,J=data
 end=d.searchsorted(c)
 i=np.arange(max(0,end-h-1));v=i+h+1
 miss=np.r_[0,np.cumsum(~allnames)]
 keep=ok[i]&ok[v]&(miss[v+1]==miss[i])
 i=i[keep];v=v[keep]
 def unit(a):
  x=a-a.mean(1,keepdims=True)
  norm=np.linalg.norm(x,axis=0)
  return np.divide(x,norm,out=np.zeros_like(x),where=norm>0)
 a,b,j=unit(U[i]),unit(U[v]),unit(J[i])
 W=[]
 for x,y in ((b,a),(b,j),(a,a)):
  w=np.exp(np.einsum('ti,tj->ij',x,y));np.fill_diagonal(w,0)
  W.append(w/w.sum(1,keepdims=True))
 return np.array(W),len(v),str(d[v[-1]]) if len(v) else ''
def effects(U,J,W):
 own=U[:,:,None]
 donor=U[:,DONORS]
 for k,x in enumerate((donor,J[:,DONORS],(own-donor)**2)):
  x=np.ascontiguousarray(x);m=x.mean(2)
  w=W[k,np.arange(17)[:,None],DONORS]
  center=x-m[:,:,None]
  def project(y):return np.einsum('tij,ij->ti',np.ascontiguousarray(y),w)
  z=project(center)
  np.testing.assert_allclose(z+m,project(x),atol=2e-14)
  yield m,z,project(np.roll(center,-1,axis=2))
def features(data,days,g):
 d,allnames,ok,U,J=data
 W,n,last=g
 u=d.searchsorted(days)-1;e=u-1
 valid=(e>=0)&ok[u]&ok[e]&(n>=22)
 X=np.zeros((len(days),17,15))
 a=u[valid];b=e[valid]
 X[valid,:,0]=1;X[valid,:,1]=U[a];X[valid,:,2]=J[a]
 for k,((m,z,p),(_,old,_)) in enumerate(zip(effects(U[a],J[a],W),effects(U[b],J[b],W))):
  X[valid,:,k+3]=m
  X[valid,:,6+3*k:9+3*k]=np.stack((z,p,old),axis=-1)
 return X,d[u],d[e]
def model(path,X):
 return np.concatenate([X[:,:,:1],np.log(path[:,:,[2]]/path[:,:,[1]]),X[:,:,1:]],axis=-1)
def cols(rule):
 j=list(range(1,4 if rule=='A' or rule.endswith('K') else 7))
 if len(rule)>1:j.append(7+3*'LJC'.index(rule[0])+'RCE'.index('R' if rule.endswith('K') else rule[1]))
 return j
def normed(x,mu,sd):
 return np.divide(x-mu,sd,out=np.zeros_like(x),where=sd>0)
def solve(mem,c,key,params,scale):
 if mem:s,v,x,r=map(np.concatenate,zip(*mem))
 else:s=v=np.array([],dtype='datetime64[D]');r=np.zeros(0);x=np.empty((0,16))
 assert (s<v).all() and (v<c).all() and np.isfinite(r).all() and (r>=0).all()
 ok=x[:,0]>0
 s,v,x,r=s[ok],v[ok],x[ok],r[ok]
 t,j,n=np.unique(s,return_counts=True,return_inverse=True)
 w=1/n[j];active=len(t)>=22;beta={}
 mu=np.zeros(16);sd=np.zeros(16)
 if len(s):
  for i,q in enumerate(x.T):
   mu[i]=q[0] if np.ptp(q)==0 else fsum(q*w)/len(t)
   sd[i]=np.sqrt(fsum(w*(q-mu[i])**2)/len(t))
 z=normed(x,mu,sd)
 for rule in RULES[5:]:
  k=cols(rule)
  X=np.column_stack([np.ones(len(r)),z[:,k]])
  b,rank,grad=optimize(X,r,w,active)
  if active:
   res=w*(1-r*np.exp(-np.einsum('ij,j->i',X,b)))
   assert np.linalg.norm([22*q+fsum(a*res) for q,a in zip(b,X.T)])<1.e-9
  params.append(dict(**key,rule=rule,active_days=len(t),last=str(v.max()) if len(r) else '',gradient=grad,**{'b'+str(i):b[i] if i<len(b) else 0. for i in range(8)}))
  for col,i in enumerate(k,1):scale.append(dict(**key,rule=rule,col=col,mu=mu[i],sd=sd[i]))
  beta[rule]=b
 return mu,sd,beta
def predict(path,X,fit):
 mu,sd,beta=fit
 z=normed(X,mu,sd)
 result=[path]
 for rule in RULES[5:]:
  b=beta[rule]
  pred=path[:,:,1]*np.exp(X[:,:,0]*(b[0]+np.einsum('tij,j->ti',np.ascontiguousarray(z[:,:,cols(rule)]),b[1:])))
  result.append(pred[:,:,None])
 F=np.concatenate(result,axis=2)
 assert F.shape[-1]==19 and np.isfinite(F).all() and (F>0).all()
 return F

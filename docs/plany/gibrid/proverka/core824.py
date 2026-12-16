from core821 import *
from collections import defaultdict
def transform(z,x,mask):
 out=np.zeros((len(x),3))
 if len(z)<22:return out
 t,mu,s=normalize(z)
 q=(x-mu)/s
 for j,col in enumerate((19,21,23)):
  cols=[*range(19),col+1]
  L=t[:,cols]
  b=np.linalg.lstsq(L,t[:,col],rcond=1e-12)[0]
  r=t[:,col]-np.einsum('ij,j->i',L,b)
  den=np.max(abs(r))
  if den>1e-10:
   d=np.sum(np.ascontiguousarray(q[:,cols])*b,axis=1)
   out[mask,j]=np.clip((q[mask,col]-d[mask])/den,-1.,1.)
 return out
def morning(x,mask):
 n=mask.sum(1)
 mean=np.sum(x*mask[:,:,None],axis=1)/np.maximum(n,1)[:,None]
 live=mask&(n>=10)[:,None]
 return live,np.where(live[:,:,None],(x-mean[:,None,:])/2,0.)
def grouping(t,i,r,x,active):
 bucket=defaultdict(list)
 for j in np.flatnonzero(active[i]):bucket[t[j]].append(j)
 ratio=np.zeros(len(t));check=np.zeros_like(x);groups=[]
 for rows in bucket.values():
  if len(rows)<10:continue
  assert len(set(i[rows]))==len(rows)
  ratio[rows]=r[rows]/np.mean(r[rows])
  check[rows]=(x[rows]-np.mean(x[rows],0))/2
  groups.append(rows)
 return groups,ratio,check
def gradient(v,idx,ratio):
 d=np.zeros((17,3))
 sel=ratio>0
 np.add.at(d,idx[sel],v[sel]*(ratio[sel,None]-1))
 return d
def cost(r,b):
 return len(b)*np.log1p(fsum(r*np.expm1(-b))/fsum(r))+fsum(b)
def train(z,idx,ratio,groups,active):
 d=gradient(z,idx,ratio)
 h=22*active.astype(float)+np.exp(1.)*np.bincount(idx,weights=ratio*np.sum(z*z,axis=1),minlength=17)
 beta=d/np.maximum(np.maximum(h,1),2*np.sum(abs(d),axis=1))[:,None]
 b=np.sum(z*beta[idx],axis=1)
 assert np.all(abs(b)<=.5+1e-11)
 delta=fsum(cost(ratio[t],b[t]) for t in groups)+11*np.sum(beta**2)
 bound=np.sum(beta*(beta*h[:,None]/2-d))
 assert delta<=bound+1.e-10*max(1.,abs(bound)) and bound<=1.e-10
 return h,beta,delta,bound
def forecast(f,x,ok,beta):
 sel,z=morning(x,ok)
 raw=np.stack([x,z],2)
 b=np.where(sel[...,None],np.sum(raw*beta[None],axis=3),0.)
 assert np.max(abs(b))<=.5+1.e-11
 q,f2=np.moveaxis(f[:,:,None]*np.exp(b),2,0)
 u=np.sum(sel*f,axis=1);a=np.sum(sel*q,axis=1)
 scale=np.divide(u,a,out=np.ones_like(u),where=a>0)
 g=np.where(sel,q*scale[:,None],f)
 assert np.all(abs(np.sum(sel*g,axis=1)-u)<=1e-11*u)
 assert np.max(abs(np.log(g/f)))<=1.+1.e-11
 return np.stack([q,f2,g],2),sel

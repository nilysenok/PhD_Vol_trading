from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.linalg import svd
from itertools import combinations
from math import fsum
import numpy as np
labels=['PR','PL','GR','GL']
def graph(s,i):
 days,di,count=np.unique(s,return_inverse=True,return_counts=True)
 names,ii=np.unique(i,return_inverse=True)
 m=len(days)+len(names)
 assert len(set(zip(di,ii)))==len(s)
 edges=coo_matrix((np.ones(len(s)),(di,ii+len(days))),shape=(m,m))
 return di,1./count[di],connected_components(edges,directed=False,return_labels=False)
def center(x,w,i):
 means=np.zeros((17,x.shape[1]))
 for k in np.unique(i):
  ix=i==k
  means[k]=np.average(x[ix],axis=0,weights=w[ix])
 return means,(x-means[i])*np.sqrt(w)[:,None]
def thin(a):return svd(a,full_matrices=False,lapack_driver='gesvd')
def mult(a,b):return np.einsum('ij,jk->ik',a,b)
def remove(a,b):return a-mult(b,mult(b.T,a))
def rank(d,rel=False):
 if rel:
  valid=not ((d>=.99e-10*d[0])&(d<=1.01e-10*d[0])).any()
  return int((d>1.e-10*d[0]).sum()),valid
 return int((d>1.e-8).sum()),not ((d>=1.e-9)&(d<=1.e-7)).any()
def angles(di,i,w,c,U,Y):
 A=center(np.eye(di.max()+1)[di],w,i)[1]
 Q,d,_=thin(A)
 n,gap=rank(d)
 assert not gap or n==A.shape[1]-c
 Q=Q[:,:A.shape[1]-c]
 e=thin(remove(Q,U))[1]
 f=thin(remove(U,Q))[1]
 k,sep=rank(e);q,ok=rank(f)
 if gap and sep and ok:
  assert q<=6 and k==n-U.shape[1]+q
 return dict(D=d,Q=e,U=f),dict(dim=n,q=q,residual=k,valid=int(gap and sep and ok),distance=np.linalg.norm(remove(Y,Q)))
def train(s,i,x,special=False):
 di,w,c=graph(s,i)
 T=di.max()+1
 common=x[:,6:46]
 assert np.array_equal(common,common[np.unique(di,return_index=True)[1]][di])
 means,Y=center(x[:,:46],w,i)
 C=Y[:,:42];F=Y[:,42:]
 u,d,r=thin(C)
 a,stable=rank(d,True)
 U=u[:,:a]
 err=np.linalg.norm(mult(u*d,r)-C)/np.linalg.norm(C)
 sub=thin(C[:,6:])[1]
 summary=dict(c=c,r=a,bound=T-c-a+6,zero=int((common[:,:36]==0.).all(0).sum()),rcommon=int((sub>d[0]*1.e-10).sum()),reconstruction=err,stable=int(stable))
 spectra=dict(C=d)
 info={}
 if special:
  parts,info=angles(di,i,w,c,U,Y[:,6:])
  spectra.update(parts)
 beta=mult(r[:a].T,mult(U.T,F)/d[:a,None])
 direct=np.eye(46)[:,42:].copy();direct[:42]=-beta
 h=mult(x[:,:46]-means[i],direct)
 weighted=h*np.sqrt(w[:,None])
 assert np.linalg.norm(weighted-remove(F,U))<=1.e-9*(1.+np.linalg.norm(F))
 rms=np.array([np.sqrt(fsum(w*v*v)/T) for v in h.T])
 ids=rms>1.e-10
 Z=weighted[:,ids]/rms[ids]/np.sqrt(T)
 spectra['Z']=thin(Z)[1] if ids.any() else np.array([])
 width,known=rank(spectra['Z'])
 if known and stable:assert width<=summary['bound']
 summary.update(zrank=width,zstable=int(known))
 return summary,spectra,info,(means,direct,rms,ids,Z)
def apply(model,x,i):
 means,direct,rms,ids,Z=model
 return mult(x[:,:46]-means[i],direct[:,ids])/rms[ids]
def analyse(model,s,i,x,theta):
 _,_,rms,ids,Z=model
 good=np.flatnonzero(ids)
 axes=[];pairs=[]
 new=apply(model,x,i)
 ds,back,n=np.unique(s,return_counts=True,return_inverse=True)
 w=1/n[back]/len(ds)
 for j,p in enumerate(good):
  z=new[:,j]
  axes.append(dict(rule=labels[p],rms=rms[p],now=np.sqrt(fsum(w*z*z)),clipped=int((abs(theta[p]*z)>.5).sum())))
 for j,k in combinations(range(len(good)),2):
  dot=fsum(Z[:,j]*Z[:,k]);sign=1 if dot>=0 else -1
  d=np.linalg.norm(Z[:,j]-sign*Z[:,k])
  move=new[:,j]-sign*new[:,k]
  now=np.sqrt(fsum(w*move*move))
  pairs.append(dict(left=labels[good[j]],right=labels[good[k]],dot=dot,sign=sign,train=d,now=now,peak=abs(move).max(),match=int(d<=1.e-8),diff=int(d<=1.e-8 and now>1.e-6)))
 return axes,pairs

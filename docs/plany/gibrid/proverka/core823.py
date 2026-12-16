from core821 import *
from collections import defaultdict
def geometry(v,w):
 n=np.linalg.norm(v);m=np.linalg.norm(w)
 if min(n,m)<=1e-12:return 0.,0.,False
 a,b=v/n,w/m;c=sum(a*b);s=np.linalg.norm(np.cross(a,b))
 return c,s,bool(c<0 or s>1.e-9)
def spread(x):
 v=np.linalg.norm(x,axis=1);s=fsum(v)
 return s*s/fsum(v*v) if s>1e-12 else 0.
def profile(ds,ts,i,x,r,active):
 ok=np.flatnonzero(active[i])
 groups=defaultdict(list);pairs=defaultdict(list)
 for k in ok:
  groups[ts[k]].append(k)
  pairs[ds[k],ts[k]].append(k)
 a=np.zeros(len(i));b=np.zeros(len(i));q=np.zeros(len(i));dev=np.zeros_like(x)
 sizeP=np.zeros(len(i),int);sizeV=sizeP.copy()
 diff=0.
 for mapping,sz,vec in [(pairs,sizeP,a),(groups,sizeV,b)]:
  for t in mapping.values():
   n=len(t)
   assert n==len(set(i[t]))
   sz[t]=n
   if n<10:continue
   total=fsum(r[t])
   vec[t]=r[t]-(total-r[t])/(n-1)
   if mapping is groups:
    q[t]=r[t]/(total/n)-1
    np.testing.assert_allclose(q[t]*total/(n-1),vec[t],rtol=1.e-12,atol=1.e-12)
    mean=x[t].mean(0)
    dev[t]=x[t]-mean
    diff+=n*sum(mean**2)
 assert (sizeP<=sizeV).all()
 P=x*a[:,None];V=x*b[:,None];Q=x*q[:,None];X=dev*q[:,None]
 out=[]
 for k in range(17):
  t=(i==k)&(sizeV>=10)
  assert len(set(ts[t]))==t.sum()
  pair=int(sum(t&(sizeP>=10)));same=int(sum(t))
  changed=int(sum(t&(sizeP<sizeV)))
  energy=np.sum(x[t]**2);remain=np.sum(dev[t]**2)
  f=dict(pair=pair,same=same,changed=changed,energy=energy,remaining=remain,ratio=remain/energy if energy>1e-12 else 0.,effQ=spread(Q[t]),effX=spread(X[t]))
  vectors=np.stack([z[t].sum(0) for z in [P,V,Q,X]])
  for code,z in zip('PVQX',vectors):
   for j,val in zip('KGE',z):f[code+j]=val
  flags=[]
  for j,code in enumerate('VQX'):
   c,s,d=geometry(*vectors[j:j+2]);f['c'+code]=c;f['s'+code]=s
   flags.append(int(d and [pair>=22 and changed>=22,same>=22 and f['effQ']>=9,same>=22 and f['effX']>=9][j]))
  f.update(zip('VQX',flags));out.append(f)
 total={k:sum(t[k] for t in out) for k in 'pair same changed energy remaining V Q X'.split()}
 energy=total['energy']
 total['ratio']=total['remaining']/energy if energy>1e-12 else 0.
 assert abs(energy-diff-total['remaining'])<=1e-11*max(1.,energy) and total['ratio']<1+1e-12
 return out,total

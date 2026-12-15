from core687 import NAMES,H,labels,np,BAD
from math import fsum,sqrt
import hashlib
SIG='S V A SR VR AR E F'.split()
PAIRS=dict(S=['SR','E','F','V'],V=['VR','E','F'],A=['AR','E','F','V','S'])
def relative(energy):
 x=np.where(np.isfinite(energy),energy,0.)
 z=x[...,None]
 den=z+x[...,None,:]
 ok=np.isfinite(energy)
 both=ok[...,None]&ok[...,None,:]
 return np.divide(z-x[...,None,:],den,where=both&(den>0),out=np.zeros_like(den))
def one(history):
 counts=np.zeros(9,dtype='<i4')
 a=np.zeros(8)
 if len(history)<23:return counts,a
 src=history[-23:-1];cur=history[-1]
 obs=np.isfinite(src).astype(float);now=np.isfinite(cur)
 hits=obs.sum(0);both=np.einsum('ta,tb->ab',obs,obs)
 G=both>=2;np.fill_diagonal(G,False)
 n=np.count_nonzero(now)
 W=np.einsum('ai,ib->ab',G.astype(float),G.astype(float))
 present=np.triu(now[:,None]&now[None,:],k=1)
 repeat=present&G
 pair=repeat&(W>0)
 num=int(pair.sum())
 counts[:]=[1,n,n*(n-1)//2,((both>=1)&present).sum(),repeat.sum(),num,n-(pair|pair.T).any(0).sum(),W[pair].sum(),int(num>0)]
 if not num:return counts,a
 h=np.divide(relative(src).sum(0),both,where=G,out=np.zeros_like(both))
 j=(hits[:,None]-hits[None,:])/22
 hg=np.einsum('ai,ib->ab',h,G.astype(float))
 p=(hg-hg.T)[pair]/(2*W[pair])
 basis=np.stack([h[pair],j[pair],p])
 assert (abs(basis)<=1+1e-14).all()
 rotated=cur.copy();rotated[now]=np.roll(cur[now],1)
 direct=relative(cur)[pair]
 a[:3]=(basis*direct).mean(1)
 a[3:6]=(basis*relative(rotated)[pair]).mean(1)
 a[6]=abs(direct).mean();a[7]=n/51
 return counts,a
def query(t,energy,days,positions):
 cut=t.searchsorted(days)
 status=np.zeros((len(days),9),dtype='<i4');values=np.zeros((len(days),8))
 for j,k in enumerate(cut):
  status[j],values[j]=one(energy[max(0,k-23):k])
 for j in positions:
  short=energy[t<days[j]].copy()
  g,v=one(short)
  np.testing.assert_equal(g,status[j]);np.testing.assert_equal(v,values[j])
 return status,values
def centre(arr):
 return arr-arr.mean(axis=0,keepdims=True)
def contrasts(groups):
 centered=[centre(x) for x in groups]
 vals=np.concatenate(centered)
 norms=np.sqrt((vals**2).sum(0));by=np.stack([np.sqrt((x*x).sum(0)) for x in centered])
 for k,others in PAIRS.items():
  for j in others:
   a,b=SIG.index(k),SIG.index(j)
   n,m=norms[a],norms[b]
   cosine=fsum(vals[:,a]*vals[:,b])/(n*m) if n*m else 0.
   names=int(np.sum((by[:,a]>1e-12)&(by[:,b]>1e-12)))
   ok=int(min(n,m)>1e-12 and abs(cosine)<1.-1.e-12)
   yield k,j,n,m,cosine,names,ok

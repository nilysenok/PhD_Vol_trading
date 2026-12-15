"""K664. Residualize on occupied observations with uniform per-row weights."""
from core660 import *
import core648
def smooth(q,x):
 return x/(q+x)
def align(x,y):
 return (2*x*y)/(x*x+y*y) if x or y else 0.
def build(t,o,c,invalid=False):
 assert t.size==o.size==c.size
 d,ret=trace(t,o,c)
 if not len(t):return np.zeros(19),np.zeros(15)
 ret=ret[d==t[-1].astype('datetime64[D]')]
 n=len(ret);q=ret@ret;bv=np.pi*.5*(abs(ret[1:])@abs(ret[:-1]));jump=max(0,q-bv)
 p=np.zeros(19);info=np.zeros(15);info[:4]=n,q,bv,jump
 if invalid or n<4 or not q or len(t)==n:return p,info
 b0=np.searchsorted(t,t[-1].astype('datetime64[D]'))
 if b0==0 or not (np.diff(t[b0:b0+3])==np.timedelta64(10,'m')).all():return p,info
 assert b0==1
 C0,O1,C1=c[0],o[1],c[1]
 r,z,w=ret[:3];g,a=np.log(O1/C0),np.log(C1/O1);b=g-a
 assert abs(r-g-a)<1.e-13 and abs(b*b-2*(g*g+a*a)+r*r)<1.e-12
 sg,sa,sr=np.sign(O1-C0),np.sign(C1-O1),np.sign(C1-C0)
 sign=sg*sa
 H0=float(sign<0)
 M=smooth(q,2*abs(g*a));T=align(b,z)
 p[:6]=M,smooth(q,2*abs(g*z)),smooth(q,g*g),smooth(q,a*a),smooth(q,g*g+a*a),sign
 p[6:12]=H0*T,H0*align(b,w),H0*align(r,z),T,M,H0
 p[12:18]=sg*M*H0,sr*M*H0,M*H0,sg,sr,H0
 p[-1]=1.
 info[4:9]=g,a,r,z,w
 info[9:]=r/np.sqrt(q),r*r/q,z/np.sqrt(q),abs(z)/np.sqrt(q),sign,jump/q
 return p,info
def query(days,panel):
 ds,(x,m,_)=panel
 j=ds.searchsorted(days)-1
 assert (j>=0).all()
 return x[j],ds[j],m[j]
def check(days,panel):
 x,ds,g=query(days,panel)
 for k in (0,-1):
  for i,(ts,op,close) in enumerate(panel[1][2]):
   eligible=ts<days[k]
   t=ts[eligible].copy();price=close[eligible].copy()
   first=max(0,t.searchsorted(ds[k])-1)
   z,a=build(t[first:],op[eligible][first:].copy(),price[first:],NAMES[i]=='IRAO' and ds[k]==BAD)
   np.testing.assert_array_equal(x[k,i],z)
   np.testing.assert_array_equal(g[k,i],a)
 return x,ds,g
def idx(j):
 return [6*j+k for k in range(1,6)]+[19+k for k in range(6) if j or k!=4]
def pairs_for(axes,days,X,j,h,xp=None,positive=False):
 base=core648.pairs_for(axes,days,X,j,h,xp,positive)
 return [(s,v,X[days.searchsorted(s),i],r) for i,(s,v,x,r) in enumerate(base)]
def decompose(mem,X):
 cleaned=[[[] for j in range(3)] for b in mem]
 pred=X[:,:,:19].copy()
 meta=[]
 for j in range(3):
  ix=idx(j);d=len(ix)
  beta=np.zeros(d);rank=pos=neg=0;before=after=0.
  if mem:
   pool0=[np.concatenate([b[j][i][2] for b in mem]) for i in range(17)]
   tot=np.concatenate(pool0)
   neg=int(np.sum((tot[:,17]==1)&(tot[:,15]<0)))
   pos=int(np.sum((tot[:,17]==1)&(tot[:,15]>0)))
   if len(tot):
    centered=np.concatenate([t-t.mean(0) for t in pool0 if len(t)])
    q=centered[:,ix];y=centered[:,6*j]
    u,a,v=np.linalg.svd(q,full_matrices=False)
    keep=a>a[0]*1.e-12;rank=int(keep.sum())
    z=np.einsum('ij,i->j',u[:,keep],y)/a[keep]
    beta=np.einsum('ji,j->i',v[keep],z)
    residual=y-np.einsum('ij,j->i',q,beta)
    before=fsum(y*y);after=fsum(residual*residual)
    assert np.max(abs(np.einsum('ij,i->j',q,residual)))<1.e-9*(1+before)
  for b,old in zip(cleaned,mem):
   for s,v,a,r in old[j]:
    c=a[:,6*j:6*j+6].copy()
    c[:,0]-=np.einsum('ij,j->i',a[:,ix],beta)
    b[j].append((s,v,c,r))
  pred[:,:,6*j]-=np.einsum('tij,j->ti',X[:,:,ix],beta)
  meta.append(dict(rank=rank,negative=neg,positive=pos,before=before,after=after,**{'beta'+str(k):x for k,x in enumerate(np.pad(beta,(0,11-d)))}))
 assert (pred[X[:,:,18]==0]==0).all()
 return cleaned,pred,meta

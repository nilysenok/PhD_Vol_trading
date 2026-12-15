from core746 import label,H,NAMES,np
from core756 import scaled
from fractions import Fraction as F
import mpmath as mp
from functools import lru_cache
mp.mp.dps=66
P10=10**12
Q=10**57
fields='last exit O I N S V E H'.split()
def rawdata(axes,s):
 a=np.full((len(s),len(axes),44,2),-1,dtype='<i8')
 for i,(ds,y) in enumerate(axes):
  idx=ds.searchsorted(s);seq=scaled(y[:idx[-1]])
  v=[(-1,-1)]*len(seq)
  for q in range(22,len(seq)):
   taps=seq[q-22:q+1]
   if None in taps:continue
   f=sum(taps[:-1])
   if f:v[q]=f,taps[-1]
  for j,t in enumerate(idx):
   if t>=66:a[j,i]=v[t-44:t][::-1]
 return a
def w(j):return F(1,(j+1)*(j+2)) if j>=0 else F()
def second(j,k):
 if min(j,k)<0:return F()
 z=j+k+1
 return F(2,z*(z+1)*(z+2))
def smooth(k):
 a=F(2,23)
 return 22*a*(a*sum((1-a)**j*w(k-j-2) for j in range(k-1))-w(k-1))
@lru_cache(None)
def kernel(h,exact):
 ks=range(h+1,h+45)
 conv=(lambda x:x) if exact else lambda x:round(x*Q)
 rows=[]
 for j,k in enumerate(ks):
  def cell(l):return second(k-23,l-23)+second(k-1,l-1)-second(k-23,l-1)-second(k-1,l-23)
  rows.append(tuple(conv(cell(l)*(1 if k==l else 2)) for l in range(h+1,k+1)))
 return [[conv(fn(k)) for k in ks] for fn in (lambda k:w(k-23),lambda k:w(k-1),smooth)],rows
def solve(row,h,exact=False):
 coeff,mat=kernel(h,exact)
 vals=[F(22*y-f,22*y+f) if f>0 else F() for f,y in row]
 a,b=vals[0],vals[22-h]
 z=vals if exact else [round(v*Q) for v in vals]
 o,i,g=(sum(t*x for t,x in zip(c,z)) for c in coeff)
 v=sum(r*sum(x*t for x,t in zip(z,c)) for r,c in zip(z,mat) if r)
 n=(o-i)**2;u=o*o+i*i
 assert n==u-2*o*i
 if exact:
  assert v>=n
  return [round(x*P10) for x in [a,b,o,i,n,u,v,g*g,b*b]]
 assert v*Q+Q**4//10**35>=n
 out=[round(a*P10),round(b*P10)]
 for x,d in [(o,2),(i,2),(n,4),(u,4),(v,3),(g*g,4)]:
  den=Q**d//P10
  t,r=divmod(x,den)
  if abs(2*r-den)*10**15<=2*den:return solve(row,h,True)
  out.append(t+int(2*r>den))
 out.append(round(b*b*P10))
 assert out[6]>=out[4]
 return out
def panel(a,h):
 return np.array([solve(row,h) for row in a.reshape(-1,44,2).tolist()],dtype='<i8').reshape((*a.shape[:2],9))
def factor(g):
 e,U=mp.eigsy(g)
 keep=[k for k in range(e.rows) if e[k]>e[e.rows-1]*mp.mpf('1e-18')]
 assert mp.norm(g*U-U*mp.diag(e))<mp.mpf('1e-34')
 return e,U,keep
def geometry(vals):
 if len(vals)==0:return [(k,0,0,0.) for k in 'NSVA']
 rows=[[P10**2,*[row[k]*P10 for k in [0,1,8,7,4,5,6]],row[2]**2,row[3]**2] for row in vals.tolist()]
 z=np.array(rows,dtype=object)
 G=mp.matrix((z.T@z).tolist())/(len(vals)*P10**4)
 out=[]
 for k,j in zip('NSVA',[5,6,7,5]):
  idx=[x for x in (list(range(8)) if k!='A' else [0,1,2,3,4,5,8,9]) if x!=j]
  allidx=idx+[j]
  A=mp.matrix([[G[t,v] for v in allidx] for t in allidx])
  e,U,keep=factor(A)
  f,W,sub=factor(A[:-1,:-1])
  rms=0.
  if len(keep)>len(sub):
   a=W.T*A[:-1,A.cols-1]
   rms=float(mp.sqrt(A[A.rows-1,A.cols-1]-sum(a[l]**2/f[l] for l in sub)))
  out.append((k,len(keep),len(sub),rms))
 return out

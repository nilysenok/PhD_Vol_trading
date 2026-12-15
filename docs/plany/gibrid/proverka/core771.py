from core746 import label,H,NAMES,np
from core592 import BAD
from math import sqrt
from functools import lru_cache
import mpmath as mp
mp.mp.dps=72
U=10**12
@lru_cache(maxsize=60000)
def step(d,e):
 return int(mp.nint(mp.log(mp.mpf(d)/mp.mpf(e))*U))
@lru_cache(maxsize=160000)
def trig(num,den):
 a=mp.mpf(num)/den
 return int(mp.nint(mp.cos(a)*U)),int(mp.nint(mp.sin(a)*U))
def codes(vals):
 a=sum(vals[:8]);b=sum(vals[8:]);p=sum(vals[::2]);q=sum(vals[1::2])
 assert a+b==p+q
 sequence=a,b,p,q,a+b,a-b,p-q
 row=[1,*sequence]
 for k,z in enumerate(sequence):row.extend(trig(z,16*U if k==4 else 8*U))
 return row
def morning(axes,s):
 calendar=np.unique(np.concatenate([d for d,v in axes]))
 panel=np.full((len(calendar),17),np.nan)
 for i,(ds,y) in enumerate(axes):
  panel[calendar.searchsorted(ds),i]=y
 panel[calendar==BAD,NAMES.index('IRAO')]=np.nan
 out=np.zeros((len(s),17,25),dtype='<i8')
 for r,j in enumerate(calendar.searchsorted(s)):
  if j<2:continue
  e,d=panel[j-2:j]
  ok=np.isfinite(e)&np.isfinite(d)&(e>0)&(d>0)
  vals=[step(float(a),float(b)) if t else None for t,a,b in zip(ok,d,e)]
  out[r,:,22]=ok.sum()-ok.astype(int)
  out[r,:,23:]=calendar[j-2:j].astype(int)
  for i in np.flatnonzero(out[r,:,22]==16):out[r,i,:22]=codes(vals[:i]+vals[i+1:])
 return out
def mul(x,y):return x[0]*y[0]-x[1]*y[1],x[0]*y[1]+x[1]*y[0]
def norm(x):return x[0]**2+x[1]**2
def conj(x):return x[0],-x[1]
def stats(z):
 return [*z[1:5],z[1]*z[2],z[3]*z[4],*z[8:22],z[16]**2,z[16]*z[17],z[17]**2]
def contrasts(n,s,output=None):
 den=n*U;vden=64*den**2
 ph=[s[k:k+2] for k in range(6,20,2)]
 vs=[];zs=[];qs=[]
 for j in range(2):
  a,b,d=ph[2*j],ph[2*j+1],ph[5+j]
  v=n*s[4+j]-s[j*2]*s[j*2+1]
  L=norm(a)*norm(b);q=norm(d)
  z=mul(mul(a,conj(b)),conj(d))
  if output is not None:
   output.update({k+str(j):val for k,val in zip('v l q over zr zi negative complex'.split(),[v/vden,L/den**4,q/den**2,int(L>q*den**2),z[0]/den**3,z[1]/den**3,int(z[0]<0),int(z[1]!=0)])})
  vs.append(v);zs.append(z);qs.append(q)
 return [(vs[0]-vs[1])/vden]+[(zs[0][i]*qs[1]-zs[1][i]*qs[0])/den**5 for i in range(2)]
def summary(block):
 a=block[block[:,0]>0].tolist()
 n=len(a)
 v=dict(total=len(block),n=n,fifteen=int((block[:,22]==15).sum()),few=int((block[:,22]<15).sum()))
 assert v['total']==n+v['fifteen']+v['few']
 items=[stats(row) for row in a]
 s=list(map(sum,zip(*items))) if n else [0]*23
 den=max(n,1)*U
 for j in range(7):
  v['c'+str(j)]=s[6+2*j]/den;v['s'+str(j)]=s[7+2*j]/den
 c,b=s[14:16]
 det=(n*s[20]-c*c)*(n*s[22]-b*b)-(n*s[21]-c*b)**2
 assert det>=0
 low=min(norm(s[i:i+2]) for i in range(6,20,2))
 v.update(det=det/den**4,rank=int(det>0),minimum=sqrt(low/den**2))
 raw=contrasts(max(n,1),s,v)
 shift=[0.]*3
 if n>1:
  for row in items:
   alt=contrasts(n-1,[i-j for i,j in zip(s,row)])
   shift=[max(t,abs(i-j)) for t,i,j in zip(shift,raw,alt)]
 v.update(dict(zip('dv dr di dropv dropr dropi'.split(),raw+shift)))
 return v,int(n>0 and 4*low>=den**2)

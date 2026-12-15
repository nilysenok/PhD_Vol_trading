from core746 import np,label,NAMES,H,BAD
from core592 import base
from fractions import Fraction
U=10**12
def code(y,p):
 b,f,g,l=(Fraction(float(v)) for v in p)
 assert min(b,f,g,l)>0
 a=b/f
 q=[round(U*r) for r in (1,a,a*(f-g)/(f+g),a*(g-l)/(g+l),Fraction(float(y))/b)]
 assert q[-1]>0 and max(map(abs,q))<2**63
 return q
def measure(a):
 n=len(a)
 if not n:return [0]*3
 # Leading positive minors via fraction-free symmetric elimination.
 x=np.array(a,dtype=object)
 M=(x.T@x).tolist()
 p=1;ans=[0]*3
 for k in range(4):
  d=M[k][k];assert d>=0
  if not d:break
  if k:ans[k-1]=int(d>n*U*p)
  for i in range(k+1,4):
   for j in range(k+1,i+1):
    q,r=divmod(d*M[i][j]-M[i][k]*M[j][k],p);assert not r
    M[i][j]=M[j][i]=q
  p=d
 return ans
def personal(day,y,s,p):
 # day covers a single personal calendar since the start of the archive.
 ix=s.searchsorted(day)
 np.testing.assert_equal(s[ix],day)
 ok=np.isfinite(y)&(y>0)
 good=np.flatnonzero(ok)
 eligible={}
 for h in H:
  v=good[good>=h]
  j=np.flatnonzero(ok[h:])
  np.testing.assert_equal(j+h,v)
  np.testing.assert_equal(day[v],day[j+h])
  eligible[h]=v
 raw=np.zeros((len(s),6),'<i8')
 for v in eligible[1]:
  j=ix[v-1]
  assert s[j]<day[v]
  raw[ix[v]]=[j+1,*code(y[v],p[j])]
 out=np.zeros((len(s),17),'<i8')
 n=day.searchsorted(s);out[:,0]=n;out[:,1]=good.searchsorted(n)
 for k,h in enumerate(H):out[:,k+2]=eligible[h].searchsorted(n)
 out[:,5]=np.union1d(eligible[1],np.union1d(eligible[5],eligible[22])).searchsorted(n)
 np.testing.assert_equal(out[:,5],out[:,2])
 def window(lo,hi):
  a,b=eligible[1].searchsorted([lo,hi])
  g=eligible[1][a:b]
  return g,[b-a,int(sum(g>=22)),int(sum(g>=5)),int(sum(g<22))]
 for k,t in enumerate(n.tolist()):
  o,fo=window(t-21,t);p0,fp=window(t-42,t-21)
  assert len(o)==fo[1]+fo[3] and (not len(o) or not len(p0) or p0[-1]<o[0])
  q=raw[ix[o]]
  assert (q[:,0]>0).all() and (day[o]<s[k]).all()
  out[k,6:]=[*fo,*fp,*measure(q[:,1:5].tolist())]
 return raw,out,[day[j] for j in eligible.values()]
def panel(axes,s,p):
 assert p.shape==(len(s),len(axes),4)
 R=[];W=[];keys=[]
 for i,(ds,y0) in enumerate(axes):
  idx=ds.searchsorted(s)
  B=np.array([base(y0[:j])[0] for j in idx])
  np.testing.assert_allclose(B,p[:,i,0],atol=0,rtol=1e-9)
  keep=(ds>=s[0])&(ds<=s[-1])
  a,b,c=personal(ds[keep],y0[keep],s,p[:,i])
  R.append(a);W.append(b);keys.append(c)
 return tuple(np.stack(x,axis=1).astype('<i8',order='C') for x in (R,W))+(keys,)

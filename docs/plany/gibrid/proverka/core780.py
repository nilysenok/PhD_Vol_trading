from core777 import np,H,BAD,NAMES,label,Fraction,U
N=17**2*U**2
def receipts(ds,axes,xp,h):
 out=np.zeros((len(ds),len(axes),2),'<i8')
 assert xp.shape==(len(ds),len(axes))
 for i,(d,y) in enumerate(axes):
  keep=(d>=ds[0])&(d<=ds[-1]);d=d[keep];y=y[keep]
  j=ds.searchsorted(d)
  np.testing.assert_equal(ds[j],d)
  for k in np.flatnonzero(y[h:]>0):
   u=j[k];t=j[k+h]
   e=round(Fraction(float(y[k+h]))*U/Fraction(float(xp[u,i])))-U
   assert e>-U and e<2**63 and u<t
   out[t,i]=[u+1,e]
  issued,=np.where(out[:,i,0]>0);src=out[issued,i,0]-1
  np.testing.assert_equal(issued,j[h:][y[h:]>0])
  np.testing.assert_equal(src,j[:-h][y[h:]>0])
 return out
def carriers(r,origin,h):
 lag=h+1
 t=origin[:-h]+h
 a=t[(r[t,:,0]==(t-h+1)[:,None]).all(1)]
 ok=(r[:,:,0]!=0).all(1)
 b=a[a>=lag];b=b[ok[b-lag]]
 c=b[b>=3*lag];c=c[ok[c-2*lag]&ok[c-3*lag]]
 return a,b,c
def parts(x,y):
 x=list(map(int,x));y=list(map(int,y))
 P=sum(x)*sum(y);D=17*sum(i*j for i,j in zip(x,y))
 return (P,D-P,D)
def lagtotal(r,t,k):
 assert (t>=k).all()
 ans=[0,0,0]
 for j in t:
  for i,q in enumerate(parts(r[j,:,1],r[j-k,:,1])):ans[i]+=q
 return ans
def check(signal,old,M,b,c,nB,nC,current2):
 a,d,e=M
 if signal=='D':
  support=old>=22 and nC>0
  senior=(old>0 and d>e>=0)
  first=common=support and senior and (c-current2)*old>=(d-e)*nC
 else:
  support=old>=22 and nB>0
  senior=old>0 and a>=d>=e>=0 and d**3<=a*e**2
  def valid(z,n):
   return support and senior and n>0 and e>0 and z>0 and z*old>=n*d and (z*old)**2<=n*n*a*d and z*old*e>=n*d**2
  first=valid(b,nB);common=valid(c,nC)
 return tuple(map(int,(senior,support,first,common)))

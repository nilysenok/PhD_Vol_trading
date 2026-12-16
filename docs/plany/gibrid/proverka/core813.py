from math762 import BAD,NAMES,np
from itertools import permutations
from functools import lru_cache
w=(-3,-1,1,3)
def dot(a,b):return sum(u*v for u,v in zip(a,b))
def ranks(z):return tuple(sum((i>j)-(i<j) for j in z) for i in z)
def adjusted(r):
 a=tuple(20*j-dot(w,r)*k for j,k in zip(r,w))
 assert sum(a)==dot(w,a)==0 and dot(a,a)<=8000
 return a
def cross(a,c):
 i=dot(a,c)
 j=dot(a[:-1],c[1:])-dot(c[:-1],a[1:])
 assert 5*i*i+4*j*j==5*dot(a,a)*dot(c,c) and abs(i)<=8000
 return i,j
@lru_cache(None)
def geom(a,c):
 A=adjusted(a);C=adjusted(c)
 i,j=cross(A,C)
 ij=[cross(A,adjusted(p)) for p in set(permutations(c)) if dot(w,p)==dot(c,w)]
 I=[u for u,v in ij]
 J=[v for u,v in ij if u==i]
 assert j in J and all(abs(v)==abs(j) for v in J)
 return i,j,len(I),len(J),max(I)-min(I),len(I)*i-sum(I),max(J)-min(J),len(J)*j-sum(J)
def signs(u,v):
 U=sum(map(abs,u));V=sum(map(abs,v))
 g=[V*i-U*j for i,j in zip(u,v)]
 t=V*sum(u)-U*sum(v)
 assert t==sum(g)
 strict=[a for a,b in zip(g,v) if not b]
 def pair(z):
  a=sum(z);return int(any(z)),(a>0)-(a<0)
 return (*pair(g),*pair(strict))
def bars(d,t,x):
 td=t.astype('datetime64[D]');m=(t-td)/np.timedelta64(1,'m')
 j=(m>=600)&(m<=1100)&(m%10==0)
 o,h,l,c=x[:,:4].T
 j&=np.isfinite(x[:,:4]).all(1)&(x[:,:4]>0).all(1)&(l<=np.minimum(o,c))&(h>=np.maximum(o,c))
 o,h,l,c=x[j,:4].T
 p=np.log(c/o)**2;q=np.log(h/o)*np.log(h/c)+np.log(o/l)*np.log(c/l)
 key=np.rint(1.e12*np.column_stack((p,q)))
 assert np.isfinite(key).all() and (key>=0).all() and (key<1.e15).all()
 i=d.searchsorted(td[j]);np.testing.assert_equal(d[i],td[j])
 z=np.full((len(d),51,2),-1,dtype=np.int64)
 z[i,((m[j]-600)/10).astype(int)]=key.astype(np.int64)
 return d,z
def entry(d,z,stop):
 result=[int(d[stop-1].astype(int)) if stop else -1,0,0]+[0]*21
 if stop<20 or BAD in d[stop-20:stop]:return result
 a=z[stop-20:stop];mask=(a[:,:,0]>=0).all(0)
 result[2]=sum(1<<int(j) for j in np.flatnonzero(mask))
 result[1]=1
 if mask.sum()<24:return result
 result[1]=2
 P,Q=a[:,mask].reshape(4,5,-1,2).sum((1,2)).T.tolist()
 j=np.flatnonzero(mask[:25]&mask[:25:-1])
 v,u=(a[:,50-j]-a[:,j]).reshape(-1,2).T.tolist()
 return result[:3]+P+Q+list(geom(ranks(P),ranks(Q)))+list(signs(u,v))+[len(j)]
def panel(s,book):
 return np.array([[entry(d,z,i) for i in d.searchsorted(s)] for d,z in book],dtype='<i8').transpose(1,0,2).copy()
def summary(x):
 d=x[:,1];a=x[d==2]
 flat=sum(not any(adjusted(ranks(r[3:7]))) or not any(adjusted(ranks(r[7:11]))) for r in a.tolist())
 row=dict(days=len(x),cold=sum(d==0),short=sum(d==1),live=len(a),slots=sum(bin(i).count('1') for i in a[:,2]),mirror=a[:,23].sum(),kp=a[:,13].sum(),kl=a[:,14].sum(),movable=sum(a[:,13]>1),ambiguous=sum(a[:,14]>1),flat=flat)
 out=[]
 for k,j in zip('XLTF',[15,17,21,19]):
  width,b=a[:,j:j+2].T
  assert not b[width==0].any()
  free=int(sum(width>0));pos=int(sum(b>0));neg=int(sum(b<0))
  row.update({k+'free':free,k+'plus':pos,k+'minus':neg,k+'zero':free-pos-neg})
  out.append(len(a)>=22 and free>=2 and pos>0 and neg>0)
 return row,out[:3]

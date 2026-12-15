from math762 import np,H,label,BAD,NAMES,prices,F
import mpmath as mp
mp.mp.dps=55
U=10**9
signals=dict(x=3,d=4,m=5)
a=(1,2,3,2,1,0,0,0,1)
b=(1,0,1,2,1,2,2,2,1)
c=(1,2,1,0,1,2,2,2,1)
d=(-1,)+b[1:]
def pair(r,u,q,L):
 if not L or None in r or None in u:return [0]*9
 t=mp.sqrt(mp.mpf(55)/(2*L))
 def trig(w):
  x=sum(i*j for i,j in zip(w,r));y=sum(i*j for i,j in zip(w,u));z=sum(i*j for i,j in zip(w[::-1],u))
  return mp.cos(t*(x-y)),mp.cos(t*(x-z)),(mp.cos(t*x)+mp.cos(t*y))/2
 A,B,C,D=map(trig,[a,b,c,d])
 jz=[A[0]-D[0],A[0]-B[0],A[1]-D[1],B[0]-C[0],B[1]-C[1],A[2]-D[2]]
 e=sum(x*x for x in r);f=sum(x*x for x in u)
 assert e+f<=q
 return [1,*[int(mp.nint(x*U)) for x in jz],round(F(U*(e+f),q or 1)),round(F(U*(f-e),q or 1))]
def one(row,q,L):
 w=[row[s:s+9] for s in (0,10,31,41)]
 j=pair(w[0],w[3],q,L);k=pair(w[1],w[2],q,L)
 n=j[0]+k[0]
 _,J,B,Z,C,G,S,_,_=[x+y for x,y in zip(j,k)]
 avg=lambda z:round(F(z,n or 1))
 return [int(L>0),sum(None not in r for r in w),n,avg(J),avg(B-J),avg(Z-J),*j,*k,avg(C),avg(G),avg(S)]
def compute(ds,series,name,subset):
 q=[v[0] for v in series]
 out=[]
 for k in subset:
  L=sum(q[k-22:k]) if k>=22 and ds[k]!=BAD and not (name=='IRAO' and BAD in ds[k-22:k]) else 0
  out.append(one(series[k][1],q[k],L))
 return np.array(out,'<i8')
def history(ds,t,p,rv,name):
 z=prices(ds,t,p)
 assert all((u>0)==(v>0) for (u,_),v in zip(z,rv))
 return ds,compute(ds,z,name,range(len(ds)))
def query(hs,s):
 a=np.zeros((len(s),len(hs),27),dtype='<i8')
 for i,(ds,z) in enumerate(hs):
  j=ds.searchsorted(s)-1;ok=j>=0
  a[ok,i]=z[j[ok]]
 return a

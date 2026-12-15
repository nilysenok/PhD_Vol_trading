from core757 import windows,label,H,NAMES,np,DQ,getcontext,scaled,fsum
from core756 import known
getcontext().prec=72
signals='OBJ'
ages=(0,5)
rules='B XP T P OR L0 L5'.split()+[x+k for x in signals for k in ('G0','I0','S0','I5')]
def impact(f,y):
 return DQ(0) if 22*y<=f else 1-(DQ(22*f)/(21*f+22*y)).sqrt()
def features(vals,i):
 own=vals[i]
 x=[v for j,v in enumerate(vals) if j!=i and v is not None]
 n=len(x)
 if own is None or n<8:return None
 z=[u for u in x if u>0];k=len(z)
 s=sum(z,DQ(0))
 if k<2:d=DQ(0)
 elif min(z)==max(z):d=DQ(n*(k-1))/(k*(n-1))
 else:d=(s*s-sum(u*u for u in z))*n/((n-1)*s*s)
 assert 0<=d<=1
 return tuple(map(float,[own,s/n,d,own*(2*d-1)]))
def panel(ax,s,h,z,cache):
 flag=z[:,:,0,0]>=0
 day=np.full((*flag.shape,2),np.datetime64('NaT','D'))
 for i,(ds,y) in enumerate(ax):
  mask=flag[:,i]
  ix=ds.searchsorted(s[mask])+h-23
  day[mask,i,:]=ds[ix[:,None]-np.array(ages)]
  assert (day[mask,i]<s[mask,None]).all()
 t=np.unique(day[flag])
 if len(t):
  raw=known(ax,t)[:,:,:2]
  for d,row in zip(t,raw):
   if d in cache:np.testing.assert_equal(cache[d][0],row)
   else:
    vals=[impact(f,y) if f>0 else None for f,y in row.tolist()]
    cache[d]=row,vals,{}
 donor=np.full((*flag.shape,2,len(ax),2),-1,dtype='<i8')
 u=np.zeros((*flag.shape,2,4))
 ready=flag.copy()
 for r,i in zip(*np.where(flag)):
  for k,d in enumerate(day[r,i]):
   row,vals,f=cache[d];donor[r,i,k]=row
   assert np.array_equal(row[i],z[r,i,k,:2])
   if i not in f:f[i]=features(vals,i)
   if f[i] is None:ready[r,i]=False
   else:u[r,i,k]=f[i]
 u[~ready]=0
 return donor,u,ready
def step(x,a,r,n,k):
 t=DQ(22)*k;d=DQ(22)
 for u,v,y,w in zip(x,a,r,n):
  if not u:continue
  t+=u*(1/(1+v)-y)/w
  d+=(u/(1+v))**2/w
 return max(DQ('-.125'),min(DQ('.125'),t/d))
def apply(row,i,p):
 par=tuple(sum(el*DQ.from_float(float(w)) for el,w in zip(p[0][j],row[j,:3])) for j in range(2))
 out=list(par)
 for k,c in enumerate([0,1,3]):
  for j,idx in [(0,0),(0,i+1),(0,(i-1)%17+1),(1,i+1)]:
   out.append((par[j] if c==3 else DQ(0))+p[1][k][j][idx]*DQ.from_float(float(row[j,c])))
 assert max(map(abs,out))<=DQ('.5')
 return list(map(float,out))

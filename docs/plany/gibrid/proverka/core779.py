from core778 import *
from core777 import H,label
names9=signals+('DM','DI','DL')
def ratio(y,x):
 k=round(U*Fraction(float(y))/Fraction(float(x)));assert k>0
 return k-U
def valid(s,t,v):
 assert (v<s).all() and (s<t).all()
def sign(lo,hi,mass):
 return int(2*lo>mass)-int(2*hi< -mass)
def expand(z):
 a=z.astype(object)
 return np.concatenate([a,a[...,:3]-a[...,3:]],axis=-1)
def evaluate(s,v,m,y,p,addr,g,vec):
 # s and v are common archive indices.
 n=m.sum(0);assert n.min()>0 and m.shape==y.shape==p.shape
 d=len(n);L=lcm(*n.tolist());D=lcm(*range(1,22))**2
 den=16*U*U*d*L*D
 w=np.array([L//k for k in n.tolist()],object)
 assert sum(w*n)==d*L
 r=np.zeros((s[-1]+1,d,9),object);t=np.zeros_like(r)
 rows=np.zeros((d,9),object);ax=rows.copy();aa=rows.copy()
 err=np.zeros(d,object);active=np.zeros(d,int)
 for j,u in enumerate(s):
  idx=np.flatnonzero(m[j]);hits=v[j,idx];assert (hits<=s[-1]).all()
  e=np.zeros(d,object)
  for i in idx:e[i]=ratio(y[j,i],p[j,i])
  err+=e
  a=addr[j];o=a[:21];q=a[21:];o=o[o>0]-1;q=q[q>0]-1
  ix=np.concatenate([o,q]);valid(u,hits,ix)
  assert len(ix)==len(set(ix)) and (ix>=0).all()
  if not len(o) or not len(q):
   assert not g[j].any();continue
  active[idx]+=1
  coeff=D//(len(o)*len(q))
  z=expand(vec[ix]);z[:len(o)]*=len(q);z[len(o):]*=-len(o)
  b=expand(g[j,:,:,0])
  assert np.array_equal(b,z.sum(0))
  wt=coeff*w*m[j];c=wt*e
  rows+=b*c[:,None]
  ax+=abs(b)*wt[:,None];aa+=abs(z).sum(0)*wt[:,None]
  r[ix]+=z*c[None,:,None]
  t[hits,idx]+=b[idx]*c[idx,None]
 assert np.array_equal(rows,r.sum(0)) and np.array_equal(rows,t.sum(0))
 assert np.array_equal(rows[:,6:],rows[:,:3]-rows[:,3:6])
 assert (ax<=aa).all()
 return den,n,active,err,rows,ax,aa,r,t
def report(arr,nms):
 den,n,active,err,G,ax,aa,r,t=arr
 assert len(n)==len(nms)
 for i,nm in enumerate([*nms,'ALL']):
  ag=lambda x:x[i] if i<len(nms) else x.sum(0)
  rr,tt=(z[:,i] if i<len(nms) else z.sum(1) for z in [r,t])
  for k,key in enumerate(names9):
   u=ag(G)[k];x=ag(ax)[k];a=ag(aa)[k]
   item=dict(signal=key,ticker=nm,n=ag(n),active=ag(active),sum_e=ag(err),G=u/den,absx=U*x/den,absa=U*a/den,bound=a/(2*den))
   for role,z in zip('RTC',[rr[:,k],tt[:,k],rr[:,k]+tt[:,k]]):
    assert z.sum()==u*(2 if role=='C' else 1)
    lo=u-max(0,z.max());hi=u-min(0,z.min())
    vals=(lo/den,hi/den,sum(abs(z))/den,np.count_nonzero(z),sign(lo,hi,a))
    item.update({role+'_'+f:v for f,v in zip(['min','max','abs','days','sign'],vals)})
   yield item

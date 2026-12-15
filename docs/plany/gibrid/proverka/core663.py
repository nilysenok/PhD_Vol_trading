"""K666. Matched breaks and phase contrasts."""
from core660 import *
FIELDS="prior start n mask ready X Y Z m1 m2 m3 alpha beta gamma T medT Q medQ F medF".split()
def first(ts,op,c,ir):
 d=ts.astype('datetime64[D]');keys,at=np.unique(d,return_index=True)
 n=np.diff(np.r_[at,len(ts)])
 assert all(np.isfinite(a).all() and (a>0).all() for a in (c,op))
 assert (np.diff(ts)>np.timedelta64(0,'s')).all()
 r=np.r_[0.,np.log(c[1:]/c[:-1])]
 z=np.r_[0.,np.abs(r[:-1]*r[1:])];z[at]=0.
 q=np.add.reduceat(r*r,at)
 bv=np.pi*.5*np.add.reduceat(z,at)
 rate=np.zeros((len(at),5))
 ix=np.where((n>=4)&(at>0)&(q>0)&((keys!=BAD)| (not ir)))[0]
 i=at[ix];ix=ix[(ts[i+1]-ts[i]==np.timedelta64(10,'m'))&(ts[i+2]-ts[i+1]==np.timedelta64(10,'m'))]
 a=at[ix]
 rate[ix]=np.stack([np.log(op[a]/c[a-1]),np.log(c[a]/op[a]),r[a],r[a+1],r[a+2]],axis=1)
 sigma=np.zeros(len(q))
 if len(q)>22:
  windows=np.lib.stride_tricks.sliding_window_view(q[:-1],22)
  sigma[22:]=np.sqrt(windows.sum(1)/22)
  if ir:sigma[22:][np.lib.stride_tricks.sliding_window_view(keys[:-1]==BAD,22).any(1)]=0
 ready=np.isin(np.arange(len(q)),ix)&(sigma>0)
 rate[~ready]=0
 
 stamps=ts.astype('datetime64[s]').astype('int64')
 prior=np.where(at,stamps[at-1],-1)
 return keys,prior,stamps[at],q,bv,sigma,ready,rate
def center(x,mask,n):
 a=np.sort(np.where(mask,x[:,None,:],np.inf),axis=2)
 r=np.arange(len(a))[:,None];k=np.arange(17)
 lower=a[r,k,(np.maximum(1,n)-1)//2];upper=a[r,k,n//2]
 m=np.where(mask.any(2),(lower+upper)/2,0.)
 return m,np.where(mask,x[:,None,:]-m[:,:,None],0)
def phase(x,s):
 c=np.cumsum(x,axis=2)
 raw=c/(abs(c)+np.where(s,s,1)[:,:,None])
 r,z,w=x.transpose(2,0,1)
 mass=r*r+z*z+w*w
 amp=abs(r)+abs(z)+abs(w)
 weight=np.where(mass,mass,1.)
 return (*raw.transpose(2,0,1),(w*w-r*r)/weight,(abs(w)-abs(r))/np.where(amp,amp,1.),(z*z+w*w)/weight)
def graph(prior,start,ready,rates,sig):
 eq=lambda x:x[:,:,None]==x[:,None,:]
 group=eq(start)&eq(prior)&ready[:,None,:]&ready[:,:,None]&(~np.eye(17,dtype=bool))
 n=group.sum(-1);flag=n>=8
 mask=group&flag[:,:,None]
 bits=(group*(1<<np.arange(17))).sum(2)
 X,Y,Z,T,Q,F=local=phase(rates[:,:,2:],sig)
 m1,m2,m3,mt,mq,mf=(center(x,mask,n)[0] for x in local)
 a,b,c=X-m1,Y-m2,Z-m3
 b0,c0=Y-m1,Z-m1
 K=lambda x,y,z:abs(2*y-x-z)*.5
 attr=np.stack([prior,start,n,bits,flag,X,Y,Z,m1,m2,m3,a,b,c,T,mt,Q,mq,F,mf],axis=2)
 attr[~flag,5:]=0
 v=np.stack([a*a-c*c,a*a-c0*c0,a*a,c*c,a*a-b*b,b*b-c*c,
  K(a,b,c),K(a,b0,c0),K(X,Y,Z),K(m1,m2,m3),abs(b),abs(a-c),
  T-mt,Q-mq,T,mt,abs(T-mt),F-mf,flag],axis=2)
 v[~flag]=0
 assert np.max(abs(v[:,:,0]-v[:,:,4]-v[:,:,5]))<3.e-15
 for j in (0,12):np.testing.assert_array_equal(v[:,:,j],v[:,:,j+2]-v[:,:,j+3])
 return v,attr
def assemble(tape,end=None,ref=None):
 personal=[]
 for i,(ts,op,c) in enumerate(tape):
  count=len(ts) if end is None else ts.searchsorted(end)
  item=first(ts[:count].copy(),op[:count].copy(),c[:count].copy(),NAMES[i]=='IRAO')
  personal.append(item)
 ds=np.unique(np.concatenate([t[0] for t in personal]))
 p=np.full((len(ds),17),-1);s=p.copy()
 sigma=np.zeros_like(p,float);ready=np.zeros_like(p,bool);rate=np.zeros(p.shape+(5,))
 if ref is not None:np.testing.assert_array_equal(ds,ref[0])
 for i,(keys,prior,start,q,bv,scale,ok,v) in enumerate(personal):
  k=ds.searchsorted(keys)
  p[k,i]=prior;s[k,i]=start
  sigma[k,i]=scale;ready[k,i]=ok;rate[k,i]=v
  if ref is not None:
   np.testing.assert_allclose(q,ref[1][k,i,1],rtol=1.e-12,atol=1.e-14)
   np.testing.assert_allclose(bv,ref[1][k,i,2],rtol=1.e-12,atol=1.e-14)
 return ds,(*graph(p,s,ready,rate,sigma),sigma,ready)
def query(days,panel):
 ds,vals,tape=panel
 j=ds.searchsorted(days)-1
 assert (j>=0).all()
 return vals[0][j],ds[j],vals[1][j]
def check(days,panel):
 ds,vals,tape=panel
 for d in [days[0],days[-1]]:
  days0,sub=assemble(tape,d)
  np.testing.assert_array_equal(ds[ds<d],days0)
  for a,b in zip(vals,sub):np.testing.assert_array_equal(a[:len(b)],b)
 return query(days,panel)

"""K665. Matched breaks and chronological cumulative regressions."""
from core660 import *
FIELDS="prior start n mask zeros ready m mA mR H HA e D Drot DR mincount maxcount".split()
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
 rate[ready]/=sigma[ready,None]+abs(rate[ready])
 stamps=ts.astype('datetime64[s]').astype('int64')
 prior=np.where(at,stamps[at-1],-1)
 return keys,prior,stamps[at],q,bv,sigma,ready,rate
def center(x,mask,n):
 a=np.sort(np.where(mask,x[:,None,:],np.inf),axis=2)
 r=np.arange(len(a))[:,None];k=np.arange(17)
 lower=a[r,k,(np.maximum(1,n)-1)//2];upper=a[r,k,n//2]
 m=np.where(mask.any(2),(lower+upper)/2,0.)
 return m,np.where(mask,x[:,None,:]-m[:,:,None],0)
def concentration(u,n):
 s=u.sum(-1)
 return np.where(s>0,np.maximum((u*u).sum(-1)/np.where(s,s*s,1.)-1/np.maximum(n,1),0.),0.)
def calc(x,e,mask):
 num=np.cumsum(x*e[:,:,None],axis=0)
 den=np.cumsum(x*x,axis=0)
 theta=num/(22.+den)
 before=np.zeros_like(theta);before[1:]=theta[:-1]
 n=np.maximum(1,mask.sum(-1))
 mu=(before*mask).sum(-1)/n
 delta=before-mu[:,:,None]
 D=(delta*x).sum(-1)/n
 return theta,D,delta
def ring(mask):
 a=np.where(mask,np.arange(17),-1)
 last=np.maximum.accumulate(a,axis=2)
 return np.where(np.roll(last,1,axis=2)<0,last[:,:,-1:],np.roll(last,1,axis=2))
def graph(prior,start,ready,rates):
 G,A,R,Z,W=rates.transpose(2,0,1)
 eq=lambda x:x[:,:,None]==x[:,None,:]
 group=eq(start)&eq(prior)&ready[:,None,:]&ready[:,:,None]&(~np.eye(17,dtype=bool))
 n=group.sum(-1);flag=n>=8
 mask=group&flag[:,:,None]
 bits=(group*(1<<np.arange(17))).sum(2)
 zeros=(group&(G[:,None,:]==0.)).sum(-1)
 m,x=center(G,mask,n);ma,xa=center(A,mask,n);mr,xr=center(R,mask,n)
 e=A-ma;u=abs(x);H0=concentration(u,n);HA=concentration(abs(xa),n)
 theta,d,dev=calc(x,e,mask)
 thetaR,dr,_=calc(xr,e,mask)
 drot=(np.take_along_axis(dev,ring(mask),axis=2)*x).sum(-1)/np.maximum(1,n)
 count=np.cumsum(mask,axis=0);prev=count-mask.astype(int)
 lo=np.where(mask,prev,len(G)+2).min(-1)
 hi=np.where(mask,prev,0).max(-1)
 attr=np.stack([prior,start,n,bits,zeros,flag,m,ma,mr,H0,HA,e,d,drot,dr,lo,hi],axis=2)
 attr[~flag,6:]=0
 v=np.stack([(m-G)*A,(ma-A)*G,(mr-G)*A,G*A,(m-G)*Z,(m-G)*W,
    H0*abs(A),HA*abs(A),u.sum(-1)/np.maximum(1,n)*abs(A),u.max(-1)*abs(A),H0,abs(A),
    abs(e-d),abs(e-drot),abs(e),abs(d),abs(e+d),abs(e-dr),flag],axis=2)
 v[~flag]=0
 return v,attr,count,theta,thetaR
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
 return ds,(*graph(p,s,ready,rate),sigma,ready)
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

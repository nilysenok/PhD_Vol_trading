from core592 import np,BAD,NAMES
from itertools import product
from numpy.lib.stride_tricks import sliding_window_view
SIG='N n l R raw bg neg soft Z cross same'.split()
PARTS=['all','common','four']
DIRECTION={'N':(0,1),'R':(3,1),'Z+':(8,1),'Z-':(8,-1)}
def grid(d,t,c):
 assert np.isfinite(c).all() and (c>0).all() and (t[1:]>t[:-1]).all()
 assert (t.astype('datetime64[10m]')==t).all()
 target=d[:,None]+np.arange(600,1101,10)*np.timedelta64(1,'m')
 j=t.searchsorted(target)
 ok=j<len(t)
 ok[ok]=t[j[ok]]==target[ok]
 ok[d==BAD]=False
 out=np.full(j.shape,np.nan)
 out[ok]=c[j[ok]]
 return out
def metrics(v):
 a,b,c,f=np.moveaxis(v,-1,0)
 q=a*a+b*b+c*c+f*f
 u=.25*((a+b)*(c+f)-2*(a*b+c*f))
 p=np.where(q>0,q,1.)
 return u,2*u/p,(a-b)*(c-f)/p,q==0
def center(x):
 u,n,l,zero=metrics(x)
 bg=np.zeros_like(n);soft=np.zeros_like(n)
 for sign in product([-1.,1.],repeat=4):
  _,sn,sl,_=metrics(abs(x)*sign)
  bg+=np.maximum(0,sn)/16
  soft+=np.maximum(0,sl)/16
 assert (n>=-1.-1.e-14).all() and (n<=.5+1.e-14).all()
 return u,n,l,zero,bg,np.maximum(0,l)-soft
def peer(v,m):
 ss=(v*v).sum((-1,-2))
 ratio=((v.sum(-2)**2).sum(-1)/np.where(ss>0,ss,1.)-1)/np.maximum(m-1,1)
 assert np.all(ratio<=1.+1.e-13)
 return np.where(ss>0,ratio,0.),ss==0
def calc(y):
 # day, name, 51
 assert y.shape[1:]==(17,51)
 good=np.isfinite(y)
 six=sliding_window_view(good,6,axis=-1).all(-1).sum(-1)
 own=sliding_window_view(good,12,axis=-1).all(-1)
 slots=own.sum(1)
 take=own&(slots[:,None,:]>=9)
 bits=(1<<np.arange(17,dtype=np.uint32))[None,:,None]
 codes=np.where(take,(own*bits).sum(1,dtype=np.uint32)[:,None,:]^bits,0).astype('<u4')
 r=np.log(y[:,:,1:]/y[:,:,:-1])
 a=sliding_window_view(r,11,axis=-1)[...,[0,1,3,4,6,7,9,10]].reshape(*own.shape,2,4)
 a=np.where(own[:,:,:,None,None],a,0.)
 assert np.isfinite(a).all()
 d,i,k=np.nonzero(take)
 u,n,l,q,bg,soft=center(a[take])
 market=np.zeros((*take.shape,2))
 ze=np.zeros_like(market,bool)
 for j in range(17):
  w=np.arange(17)!=j
  b=a[:,w].transpose(0,2,3,1,4)
  market[:,j],ze[:,j]=peer(b,(slots-own[:,j])[:,:,None])
 m=market[take]
 p=np.maximum(n,0.)
 mult=lambda z:z[:,0]*z[:,1]
 cross=(n[:,::-1]*m).mean(1);same=(n*m).mean(1)
 Z=(n[:,0]-n[:,1])*(m[:,1]-m[:,0])*.5
 np.testing.assert_allclose(Z,cross-same,atol=2.e-15,rtol=0.)
 features=np.zeros((*take.shape,len(SIG)))
 features[take]=np.column_stack((u.mean(1),n.mean(1),l.mean(1),mult(p-bg),mult(p),mult(bg),mult(np.maximum(-n,0.)-bg),mult(soft),Z,cross,same))
 zero=np.zeros_like(take,int);zero[take]=q.sum(1)
 counts=np.stack((six,own.sum(2),take.sum(2),zero.sum(2),np.where(take[:,:,:,None],ze,False).sum((2,3))),axis=-1)
 def avg(w):
  cnt=take[:,:,w].sum(2)
  return features[:,:,w].sum(2)/np.where(cnt>0,cnt,np.nan)[:,:,None]
 return codes,counts,avg(slice(None)),avg(slice(0,40,12))
def inquire(cal,price,own,days):
 idx=np.column_stack([cal.searchsorted(d[d.searchsorted(days)-1]) for d in own])
 assert np.all(cal[idx]<days[:,None])
 unique,rev=np.unique(idx,return_inverse=True)
 rev=rev.reshape(idx.shape)
 j=np.arange(17)
 vals=[calc(price[ix]) for ix in np.array_split(unique,(len(unique)+31)//32)]
 return (cal[idx],*[np.concatenate(z)[rev,j] for z in zip(*vals)])

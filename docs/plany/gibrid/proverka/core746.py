from core744 import marks,H,np,NAMES,law
from core591 import labels,pd,BAD
rules='B XP T P OR GL GD GI GS ML MD MI MS FL FD FI FS'.split()
def label(raw,s,h):
 a=raw[raw.date.between(pd.Timestamp(s[0]),pd.Timestamp(s[-1]))]
 y=np.full((len(s),17),np.nan); v=np.full(y.shape,np.datetime64('NaT','D'))
 for i,t in enumerate(NAMES):
  z=a[a.ticker==t].sort_values('date')
  d=z.date.to_numpy(dtype='datetime64[D]'); r=z.rv.to_numpy(float)
  j=s.searchsorted(d[:-h]);v[j,i]=d[h:];y[j,i]=r[h:]
 train=(y>0)&~((np.array(NAMES)=='IRAO')&(v==np.datetime64(BAD,'D')))
 for flag in [False,True]:
  u,t=labels(raw,s,h,block_end=s[-1],train=flag)
  k=train if flag else y>0
  np.testing.assert_equal(k,u>0)
  np.testing.assert_equal(u[k],y[k])
  np.testing.assert_equal(v[k],t[k].astype('datetime64[D]'))
 return y,v,train
def tmin(u,a,w,k,r):
 l=-.25;h=.25
 def g(t):return np.sum(w*u*(r-1/(1+a+t*u)))+22*(t-k)
 if g(l)>=0:return l
 if g(h)<=0:return h
 for _ in range(64):
  m=(l+h)*.5;z=g(m)
  if z==0:return m
  if z>0:h=m
  else:l=m
 return .5*(l+h)
def exposure(p):
 return np.stack(((p[...,1]+p[...,2])*.5+p[...,3],(p[...,1]-p[...,2])*.5),-1)
def fit(old,cut):
 par=np.zeros((17,3))
 if not old:return 0.,0.,par
 t,i,v,e,r=[np.concatenate(a) for a in zip(*old)]
 assert (v<cut).all()
 days,j,n=np.unique(t,return_counts=True,return_inverse=True)
 if len(days)<22 or len(np.unique(i))<17:return 0.,0.,par
 for k in range(17):par[k,1:]=e[i==k].mean(axis=0)
 x,z=(e-par[i,1:]).T
 w=1/n[j];alpha=tmin(x,0,w,0,r);a=alpha*x
 beta=tmin(z,a,w,0,r)
 for k in range(17):
  q=i==k;par[k,0]=tmin(z[q],a[q],1,beta,r[q])
 return alpha,beta,par
def issue(e,model):
 a,b,p=model
 x,z=np.moveaxis(e-p[None,:,1:],-1,0)
 y=x*a;d=z*p[:,0]
 actions=np.stack([y,y+b*z,y+d,y+np.roll(d,1,axis=1)],-1)
 assert abs(actions).max()<=.5+1e-14
 return actions
def effect(b,r,w,v,other=None):
 linear=(w*b*(1-r)).sum()
 cost=(w*(b-np.log1p(b))).sum()
 row=w*(np.log1p(b)-r*b)
 _,idx=np.unique(v,return_inverse=True)
 sub=np.bincount(idx,weights=row)
 gain=row.sum()
 logpart=route=0.
 if other is not None:
  route=(w*r*(other-b)).sum();logpart=(w*np.log((1+b)/(1+other))).sum()
  assert abs(route+logpart-gain+(w*(np.log1p(other)-r*other)).sum())<1.e-11
 flips=(abs(gain)>1.e-12)&(abs(gain-sub)>1.e-12)&(gain*(gain-sub)<0)
 return dict(linear=linear,cost=cost,gain=gain,dates=len(sub),win=int((sub>1.e-12).sum()),flips=int(flips.sum()),route=route,logpart=logpart)

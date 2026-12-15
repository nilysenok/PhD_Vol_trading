from core766 import *
from math import lcm
from decimal import Decimal as DQ,getcontext
from core759 import mp
mp.mp.dps=90
getcontext().prec=83
den=lcm(*range(1,18))
rules='B XP T P OR'.split()+[k+'_'+r for k in 'LSW' for r in ['F0','T','V','O']]
def unique():
 assert len(set(rules))==len(rules)==17
def dec(x):return DQ.from_float(float(x))
def controls(x,k):
 w,e,y=design(x,k)
 return w+e+[y]
def calibrated(y,j,F):
 assert 0<=j<=y and y>0 and F>0
 return (dec(y)-dec(j))/dec(F),int(j>0),dec(j)/dec(F)
def norm(x,w):
 a=np.array(x,object)
 g=mp.matrix((a.T@(a*np.array(w,dtype=object)[:,None])).tolist())/(U**2*sum(w))
 z=g[:-1,:-1]
 e,T=mp.eigsy(z)
 assert mp.norm(z*T-T*mp.diag(e))<=mp.mpf('1e-35')*max(1,max(map(abs,z)))
 inds=[i for i in range(len(e)) if e[i]>mp.mpf('1e-18')*e[len(e)-1]]
 d=g[:-1,g.cols-1]
 r=T.T*d
 for i in range(len(e)):r[i]=r[i]/e[i] if i in inds else 0
 beta=T*r
 vec=mp.matrix(list(beta)+[-1])
 var=(vec.T*g*vec)[0]
 if abs(var)<mp.mpf('1e-65'):var=mp.mpf(0)
 return len(inds),[DQ(str(t)) for t in beta],DQ(str(mp.sqrt(var)))
def prepare(rows,cut):
 if not rows:return dict(rank=0,beta=[],sigma=DQ(0),p=DQ(0),a=DQ(0),c=DQ(0),m=DQ(0))
 assert max(t[-1] for t in rows)<cut
 x,w,c,i,d,_=zip(*rows)
 rank,beta,sigma=norm(x,w)
 mean=lambda v:DQ(sum(a*b for a,b in zip(w,v)))/sum(w)
 c,p,d=map(mean,[c,i,d])
 return dict(rank=rank,beta=beta,sigma=sigma,p=p,a=d/p if p else DQ(0),c=c,m=c+d)
def pack(x,k,s,v,m,y,j,F):
 use=m&usable(x,k)
 sizes=use.sum(1)
 for t,i in zip(*np.where(use)):
  assert s[t]<v[t,i]
  yield (controls(x[t,i],k),den//int(sizes[t]),*calibrated(y[t,i],j[t,i],F[t,i]),v[t,i])
def grid(x,model):
 return int(((DQ(x[-1])-sum(b*a for b,a in zip(model['beta'],x)))/model['sigma']).to_integral_value())
def slopes(model,rows):
 a,p,c,m=[model[q] for q in 'apcm']
 t=[DQ(0)]*5
 z=DQ(22)
 for x,w,C,I,D,v in rows:
  w=DQ(w)/den;r=DQ(grid(x,model))/U
  z+=w*r*r
  parts=C-c,a*(I-p),D-a*I,C+D-m,-m*(I-p)
  for q,vv in enumerate(parts):t[q]-=w*r*vv
 t=[a/(z*m) for a in t]
 assert abs(sum(t[:3])-t[3])<DQ('1e-35')
 return t
def apply(X,k,F,model,t,ready):
 ok=usable(X,k)&ready
 prob=np.full((*ok.shape,2),.5)
 vals=np.repeat(F[:,:,None],4,axis=2)
 b=np.zeros_like(vals);x=np.zeros(ok.shape,object)
 cap=np.zeros((*ok.shape,3),bool)
 T=t[3];V=t['wls'.index(k)]
 for i,j in zip(*np.where(ok)):
  x[i,j]=grid(controls(X[i,j],k),model)
  r=DQ(x[i,j])/U
  f=F[i,j]*float(model['m'])
  for u,theta in enumerate([DQ(0),T,V,T-V]):
   z=r*theta
   if u:cap[i,j,u-1]=abs(z)>DQ('.5')
   b[i,j,u]=float(max(DQ('-.5'),min(z,DQ('.5'))))
   vals[i,j,u]=f/(1+b[i,j,u])
  if k=='l':
   p=model['p'];prob[i,j]=float(p),float(min(1,max(0,p+t[4]*r)))
 return vals,b,x,cap,prob

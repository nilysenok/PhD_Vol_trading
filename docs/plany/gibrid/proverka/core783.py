from core780 import H,np,NAMES,U,label,receipts,carriers
from fractions import Fraction
from math import lcm
rules='B XP T P OR F0'.split()+[k+'_'+v for k in 'UVWK' for v in 'FDPN']
def rel(a,b):
 x,y=float(a).as_integer_ratio();z,w=float(b).as_integer_ratio()
 num=x*w-z*y;den=x*w+z*y
 assert abs(num)<den
 return Fraction(num,den)
def one(Y,B,fd,fs):
 z=np.zeros((17,5),'<i8')
 if not (Y>0).all():return z
 p=[rel(y,b) for y,b in zip(Y,B)]
 q=[rel(w,x) for w,x in zip(fs,fd)]
 cross=sum(x*y for x,y in zip(p,q));sq=sum(x*x for x in p)
 sp=sum(p);sq2=sum(q)
 for i,(x,y) in enumerate(zip(p,q)):
  u=(17*x-sp)/32;v=(17*y-sq2)/32
  values=[u,v,v*(cross-x*y)/16,v*(sq-x*x)/16]
  assert max(map(abs,values))<=1
  z[i]=[1,*[round(x*U) for x in values]]
 return z
def window(s,Y,p,j):
 if s==0:return np.zeros((17,5),'<i8')
 return one(Y[s-1],p[s-1,:,0],p[s-1,:,j],p[s,:,j])
def graph(archive,h):
 if archive:
  days=np.concatenate([s for s,x in archive])
  z=np.concatenate([x for s,x in archive]).astype(object)
 else:
  days=np.array([],int);z=np.empty((0,17,4),object)
 assert (np.diff(days)>0).all() and len(days)==len(z)
 n=len(days);k=n*(n-1)//2
 _,i,j=np.intersect1d(days+h,days-1,return_indices=True)
 assert (j>i).all()
 adj=n-1-np.bincount(np.r_[i,j],minlength=n)
 variation=np.any(z!=z[:1],axis=(0,1)).sum() if n else 0
 return dict(n=n,k=k,c=len(i),apart=k-len(i),minimum=int(min(adj)) if n else 0,variation=int(variation)),i,j,z
def warm(info):
 return info['n']>=22 and info['minimum']>0 and info['variation']==4
def solve(z,r,i,j,mode):
 if mode=='P':z=np.roll(z,1,axis=1)
 n=len(z);k=n*(n-1)//2-len(i)
 sx=z.sum(0);sr=r.sum(0)
 num=n*(z*r).sum(0)-sx*sr
 var=n*(z*z).sum(0)-sx*sx
 if mode!='D':
  diff=z[i]-z[j]
  num-=(diff*(r[i]-r[j])).sum(0)
  var-=(diff*diff).sum(0)
  factor=Fraction(n,2*k*U*U)
 else:factor=Fraction(1,n*U*U)
 m=[Fraction(22*U+t,U*(22+n)) for t in sr]
 G=[v*factor/b for v,b in zip(num,m)]
 V=[v*factor for v in var]
 assert min(V)>=0
 theta=max(Fraction(-1,4),min(Fraction(1,4),-sum(G)/(22*17+sum(V))))
 return np.array([G,V,[Fraction(t,n*U) for t in sx],m,[theta]*17],float)
def issue(x,xp,archive,ratios,h):
 info,i,j,z=graph(archive,h)
 live=warm(info)
 if live:
  r=np.concatenate(ratios).astype(object)
  assert len(z)==len(r) and (r>0).all()
 f=np.repeat(xp[:,:,None],17,axis=2);bets=[];pars=[]
 for k,name in enumerate('UVWK'):
  for l,mode in enumerate('FDP'):
   if live:
    G,V,mu,m,t=solve(z[:,:,k],r,i,j,mode)
   else:
    G=V=mu=t=np.zeros(17);m=np.ones(17)
   for a,nm in enumerate(NAMES):pars.append(dict(rule=name+'_'+mode,ticker=nm,G=G[a],V=V[a],mu=mu[a],m=m[a],theta=t[a]))
   val=x[:,:,1+k]/U
   if mode=='P':val=np.roll(val,1,axis=1)
   bet=np.where(x[:,:,0]==1,(val-mu)*t,0.)
   assert (abs(bet)<=.5).all()
   f[:,:,1+4*k+l]=xp*m/(1+bet)
   if not l:
    f[:,:,0]=xp*m;f[:,:,4+4*k]=xp/(1+bet);bets.append(bet)
 assert np.isfinite(f).all() and (f>0).all()
 return f,np.stack(bets,2),pars

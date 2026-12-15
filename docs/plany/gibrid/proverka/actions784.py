from core784 import *
def actions(x,xp,archive,ratios,h):
 info,i,j,z=graph(archive,h);live=warm(info)
 if live:
  r=np.concatenate(ratios).astype(object)
  t=np.concatenate([s+h for s,a in archive])
  assert len(z)==len(r) and (r>0).all()
 f=np.repeat(xp[:,:,None],30,axis=2);bets=np.zeros_like(f);pars=[];slopes=[]
 for k,name in enumerate('UVWK'):
  if live:
   G,V,mu,m,t0=solve(z[:,:,k],r,i,j,'F')
   S,d,v,M,dd,A=fit(z[:,:,k].astype(float)/U,r.astype(float)/U,t,h,i,j,m)
  else:
   mu=d=v=t0=np.zeros(17);m=M=np.ones(17)
   S=dict.fromkeys('h0 c eta T N ND q rho rhoD T0 N0 beta'.split(),0.)
  pars.append(dict(signal=name,**S))
  c=S['c'];q=S['q'];s=c+S['rho']*q*d
  for a,nm in enumerate(NAMES):slopes.append(dict(signal=name,ticker=nm,mu=mu[a],m=m[a],M=M[a],delta=d[a],v=v[a]))
  f[:,:,0]=xp*m;f[:,:,1]=xp*M
  z0=np.where(x[:,:,0]==1,x[:,:,1+k]/U-mu,0.)
  for l,theta in enumerate([t0,c,c+q*d,c+q*v,s,c+S['rhoD']*q*d,s]):
   b=z0*theta
   assert abs(b).max()<=.5+1e-12
   bets[:,:,2+7*k+l]=b
   f[:,:,2+7*k+l]=xp*(M if l==6 else m)/(1+b)
 assert np.isfinite(f).all() and (f>0).all()
 return f,bets,pars,slopes

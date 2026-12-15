"""K602. Independent date-weighted slope solver, restricted Newton system."""
from core597 import *
RULES='B XP O P I I0 G A A0 D J J0 N AJ'.split()
def samples(axes,dates,pack,h):
 chunks=archive(axes,dates,pack,h)
 return [(d[d.searchsorted(v)-h],v,x,r) for (d,y),(x,r,v) in zip(axes,chunks)]
def pool599(parts,c):
 obs=[]
 for i in range(17):
  s,v,x,r=[np.concatenate(col) for col in zip(*(p[i] for p in parts))]
  assert (s<v).all() and (v<c).all() and np.all(s[1:]>s[:-1]) and (v[1:]>v[:-1]).all()
  obs.append((s,v,x,r))
 return obs
def graph(data):
 s=np.concatenate([a[0] for a in data])
 ind=np.repeat(np.arange(17),[len(a[0]) for a in data])
 x=np.vstack([a[2] for a in data]);r=np.concatenate([a[3] for a in data])
 days,inv,count=np.unique(s,return_inverse=True,return_counts=True)
 w=1./count[inv]
 z=x[:,9]
 bc=lambda which:np.bincount(ind[which],minlength=17)
 stats={'n':bc(slice(None)),'nonzero':bc(abs(z)>1e-10)}
 available=(stats['n']>=22)&(stats['nonzero']>=2)
 raw={}
 d=x[:,11];u=x[:,3]
 for rule,diff in [('A',d),('D',d/(1-abs(d))+u/(1-abs(u)))]:
  inc=diff>1e-10
  n=stats['n'+rule]=bc(inc);m=stats['m'+rule]=bc(inc&(u<=1e-10))
  a=(m+11.)/(n+22.)
  raw[rule]=np.outer(a,a)+np.outer(1-a,1-a)
 table=[dict(zip(zip(s,v),r)) for s,v,x,r in data]
 info=[]
 for key in ('J','N'):raw[key]=np.zeros((17,17))
 for i in range(17):
  for j in range(i):
   common=sorted(table[i].keys() & table[j].keys())
   left=np.array([table[i][t] for t in common])
   right=np.array([table[j][t] for t in common])
   row=dict(i=j,j=i,n=len(common))
   for key,cut in [('J',2.),('N',1.)]:
    den=row['n'+key]=int((np.maximum(left,right)>cut).sum())
    num=row['m'+key]=int((np.minimum(left,right)>cut).sum())
    raw[key][i,j]=raw[key][j,i]=(1+num)/(2+den)
   info.append(row)
 weights={'G':(1-np.eye(17))/16}
 for key,a in raw.items():
  np.fill_diagonal(a,0)
  weights[key]=a*(17/fsum(a.flat))
 for key in 'AJ':weights[key+'0']=np.roll(weights[key],(-1,-1),axis=(0,1))
 weights['AJ']=(weights['A']+weights['J'])/2.
 return (ind,r,w,z,available,len(days)),weights,stats,info
def functions(batch,links,rule):
 i,r,w,z,ok,ns=batch
 use=np.r_[rule!='P',ok&(rule!='O')] & (ns>=22)
 X=np.column_stack([np.ones(17),np.eye(17)])[:,use]
 penalty=np.diag(np.r_[22.,np.repeat(22./17,17)])
 if rule in links:
  graph=links[rule]
  penalty[1:,1:]+=22/17.*(np.diag(graph.sum(1))-graph)
 penalty=penalty[np.ix_(use,use)]
 def eval599(theta):
  t=(X@theta)[i]*z
  p=r*np.exp(-t)
  v=np.dot(w,p+t)+np.dot(theta,penalty@theta)/2
  g=X.T@np.bincount(i,w*z*(1-p),minlength=17)+penalty@theta
  H=np.einsum('ij,ik,i->jk',X,X,np.bincount(i,p*w*z*z,minlength=17))+penalty
  return v,g,H
 return use,eval599
def estimate(batch,links,rule):
 use,func=functions(batch,links,rule)
 beta=np.zeros(18);t=beta[use]
 if len(t)==0:return beta,0.
 for j in range(80):
  loss,g,A=func(t)
  norm=np.linalg.norm(g)
  if norm<=1e-12:
   beta[use]=t
   return beta,norm
  step=np.linalg.solve(A,g)
  for k in range(40):
   candidate=t-step/2**k
   lnew,gnew,_=func(candidate)
   if np.linalg.norm(gnew)<norm:
    t=candidate;break
  else:raise ArithmeticError((rule,norm))
 raise AssertionError('no convergence')
def assignment(i,available):
 return np.r_[i[0],np.where(available,np.roll(i[1:],-1),0.)]
def prediction(X,xp,B,beta):
 z=np.nan_to_num(X[:,:,9])
 loadings=np.array([a[0]+a[1:] for a in beta]).T
 levels=xp[:,:,None]*np.exp(z[:,:,None]*loadings[None,:,:])
 assert np.isfinite(levels).all() and (levels>0).all()
 return np.concatenate([B[:,:,None],xp[:,:,None],levels],axis=2)

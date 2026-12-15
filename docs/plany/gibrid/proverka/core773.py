from core772 import *
from core771 import summary
rules='B XP T P OR F0'.split()+[k+'_'+r for k in 'CSDL' for r in 'FXM']
def make_model(old,k):
 n=len(old)
 if not n:return None
 sums=[0]*42
 for _,z,r in old:
  sums=[a+b for a,b in zip(sums,record(z,r))]
 fields,vals,m,phi=fit(sums)
 if not (fields['identified'] and fields['divide']):return None
 scale=mp.sqrt(2) if k=='D' else mp.mpf(1)
 left,right=(18,22) if k=='D' else (16,18)
 data=np.array([z[left:right] for _,z,_ in old],object)
 a=data.sum(0);g=data.T@data
 mu=mp.matrix(a.tolist())/(n*U*scale)
 cov=mp.matrix((n*g-np.outer(a,a)).tolist())/(n*U*scale)**2
 tensor=lambda v:mp.matrix([w for u in v for w in [u.real,u.imag]])/scale
 direct=tensor(m[5:] if k=='D' else m[4:5])
 signal=tensor([vals['T' if k=='S' else 'L']]) if k in 'SL' else direct
 return fields['mu'],left,right,scale,mu,solve(n,cov,signal,direct)
def solve(n,cov,signal,direct):
 z=mp.lu_solve(cov+(mp.mpf(22)/n)*mp.eye(cov.rows),signal)
 c=1/(4*max(1,(1+mp.mpf('2e-12'))*mp.norm(z)))
 t=-c*z
 actual=-mp.fdot(t,direct)-2*mp.fdot(t,cov*t)
 ideal=c*(1-2*c)*mp.fdot(signal,z)
 if signal==direct:assert actual+mp.mpf('1e-11')>=ideal
 return t,dict(vnorm=float(mp.norm(signal)),tnorm=float(mp.norm(t)),c=float(c),bound=float(actual),ideal=float(ideal))
def issue(X,F,old,ready):
 mu=np.ones_like(F);bet=np.zeros((*F.shape,4))
 params=[]
 for i,rec in enumerate(old):
  for j,k in enumerate('CSDL'):
   par=dict(ticker=NAMES[i],signal=k,n=len(rec),mu=1.,vnorm=0.,tnorm=0.,c=0.,bound=0.,ideal=0.,actions=0,maximum=0.)
   if ready:
    m,left,right,scale,center,(t,stats)=make_model(rec,k)
    ok=X[:,i,0]>0
    mu[ok,i]=float(m)
    offset=mp.fdot(t,center)
    coeff=[v/(U*scale) for v in t]
    for q in np.flatnonzero(ok):
     bet[q,i,j]=float(mp.fdot(coeff,X[q,i,left:right].tolist())-offset)
    par.update(mu=float(m),**stats,actions=int(ok.sum()),maximum=abs(bet[:,i,j]).max())
   params.append(par)
 f=F*mu
 assert abs(bet).max()<=.5
 estimates=[f]
 for j in range(4):
  b=bet[:,:,j]
  estimates.extend([f/(1+b),F/(1+b),f/(1-b)])
 a=np.stack(estimates,2)
 assert (a>0).all() and np.isfinite(a).all()
 return a,bet,params

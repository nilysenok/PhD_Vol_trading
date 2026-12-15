"""K646. Distinct indices via third-order exclusion identities."""
from core642 import *
from core639 import optimize
import core642
def moment(X,Y,J,channel):
 n=J.sum(1)
 x=np.where(J,X,0.)
 y=np.where(J,Y,0.)
 energy=np.sqrt(np.sum(x*x+y*y,axis=1)/n)
 assert np.all(n>=8) and np.all(energy>0)
 x=x/energy[:,None];y=y/energy[:,None]
 a,b,factor=[(x,x,1),(x,y,1),(y,x,-1)][channel]
 def distinct(u,v):
  # Choose the fourth name, compute ordered cubic sum over the remaining ones.
  q=u*u;z=q*u
  m=u.sum(1)[:,None]-u
  s=q.sum(1)[:,None]-q
  t=z.sum(1)[:,None]-z
  return factor*((m*m*m-3*m*s+2*t)*v).sum(1)/(n*(n-1)*(n-2)*(n-3))
 signs=(-1)**np.arange(17)
 return np.column_stack([distinct(a,b),distinct(a*signs,b*signs),factor*(a.sum(1)/n)**3*(b.sum(1)/n),((x*x+y*y)**2).sum(1)/n**2])
def extras(R):
 obs=R[:,:,:50].reshape(len(R),17,25,2)
 ok=np.isfinite(obs).all(3)
 raw=np.where(ok[:,:,:,None],np.sign(obs),0).astype(int)
 a,b=np.moveaxis(raw.sum(1,keepdims=True)-raw,3,0)
 n=ok.sum(1,keepdims=True)-ok
 strong=(n>=8)&(a*a>=2*n)&(b*b>=2*n)
 hits=[(n>=8)&(a*a>=4*n)&(b*b<n),strong&(a*b>0),strong&(a*b<0)]
 out=np.zeros((len(R),17,12))
 for j,u in enumerate(hits):
  d,i,k=np.where(u)
  J=ok[d,:,k];J[np.arange(len(i)),i]=False
  assert (J.sum(1)==n[d,i,k]).all()
  z=moment(obs[d,:,k,0],obs[d,:,k,1],J,j)
  v=out[:,:,4*j:4*j+4]
  np.add.at(v,(d,i),z)
  v/=np.maximum(u.sum(2,keepdims=True),1)
 counts=np.stack([m.sum(2) for m in hits],axis=2)
 assert np.isfinite(out).all()
 return out,counts
def query(days,dates,obs,archive):
 X,u=inputs(days,archive)
 sel=~np.isnat(u)
 assert (u[sel]<np.broadcast_to(days[:,None],u.shape)[sel]).all()
 unique=np.unique(u[sel])
 loc=dates.searchsorted(unique)
 assert (dates[loc]==unique).all()
 scores,nhit=extras(obs[loc].copy())
 ix,iy=np.where(sel);z=unique.searchsorted(u[sel])
 assert np.array_equal(nhit[z,iy],X[ix,iy,2:5])
 buf=np.zeros((*u.shape,12));buf[ix,iy]=scores[z,iy]
 return np.concatenate([X,buf],axis=2),u
def rows_for(seq,j,X,days):
 train=[]
 for i,(s,v,e,r) in enumerate(seq):
  q=days.searchsorted(s);ok=(e[:,j]==1)&(X[q,i,2+j]>0)
  assert (days[q]==s).all()
  train.append((s[ok],v[ok],X[q[ok],i,14+4*j:18+4*j],r[ok]))
 return train
def prepare(mem,j,k):
 seq=pool([x[j] for x in mem])
 counts=np.array([len(z[0]) for z in seq])
 centers=np.array([fsum(z[2][:,k])/len(z[0]) if len(z[0]) else 0. for z in seq])
 variation=np.array([np.ptp(z[2][:,k]) if len(z[0]) else 0. for z in seq])
 eligible=variation>1.e-12
 days,v,raw,ratio,ids=map(np.concatenate,zip(*[(s[ok],v[ok],x[ok,k],r[ok],np.full(len(s[ok]),i,int)) for i,(s,v,x,r) in enumerate(seq) for ok in [np.full(len(s),eligible[i],bool)]]))
 unique,idx,num=np.unique(days,return_inverse=True,return_counts=True)
 return counts,centers,variation,unique,ids,raw,ratio,1/num[idx],v
def regress(mem,beta,c):
 params={}
 for j,t in enumerate('FPR'):
  mu=beta[t+'R'][4][:,1]
  for k,mode in enumerate('RLGE'):
   counts,ctr,spread,ds,ids,x,r,w,v=prepare(mem,j,k)
   assert (v<c).all()
   info=dict(n=counts,mean=ctr,spread=spread,days=len(ds),scale=0.,global_slope=0.,personal=np.zeros(17),err=0.,local_err=np.zeros(17))
   if len(ds)>=22:
    scale=np.sqrt(fsum(w*(x-ctr[ids])**2)/len(ds))
    Z=(x-ctr[ids])/scale
    assert abs(fsum(w*Z*Z)-len(ds))<=1.e-10
    response=r/mu[ids]
    slope,_,err=optimize(Z,w,response)
    info.update(scale=scale,global_slope=slope,err=err)
    for i in np.unique(ids):
     ok=ids==i
     info['personal'][i],_,info['local_err'][i]=optimize(Z[ok],np.ones(ok.sum()),response[ok])
   params[t+mode]=info
  params[t+'U']=dict(params[t+'R'],personal=np.zeros(17),local_err=np.zeros(17))
 return params
def forecasts(path,X,beta,fit):
 parent,prob=core642.predict(path,X[:,:,:14],beta)
 F=parent.copy();assign={};clips={}
 for j,t in enumerate('FPR'):
  pc=t+'R';p=prob[pc];base=parent[:,:,RULES.index(pc)]
  _,pi,_,_,mu,active=beta[pc]
  for mode in 'RLEGUC':
   rule=t+mode;b=np.zeros_like(base)
   if mode!='C':
    q=fit[rule]
    if q['days']>=22:
     col=X[:,:,14+j*4+'RLGE'.index('R' if mode=='U' else mode)]
     Z=(col-q['mean'])/q['scale']
     alpha=q['n']/(q['n']+22) if mode!='U' else 0.
     theta=(1-alpha)*q['global_slope']+alpha*q['personal']
     b=np.where(active&(q['spread']>1.e-12)&(X[:,:,2+j]>0),Z*theta,0.)
   clips[rule]=(abs(b)>.5).sum(0)
   b=np.clip(b,-.5,.5)
   assign[rule]=b
   contribution=p*mu
   contribution[:,:,1]/=1+b
   updated=path[:,:,1]*(contribution.sum(2)/(pi*mu).sum(1))
   F[:,:,RULES.index(rule)]=np.where(b!=0,updated,base)
 assert np.isfinite(F).all() and (F>0).all()
 return F,{t+'R':prob[t+'R'] for t in 'FPR'},assign,clips

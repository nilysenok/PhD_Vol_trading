"""K647. Historic pair-specific moments with original signs."""
from core642 import *
from core643 import prepare,optimize
import core642
def extras(R):
 obs=R[:,:,:50].reshape(len(R),17,25,2)
 ok=np.isfinite(obs).all(3)
 raw=np.where(ok[:,:,:,None],np.sign(obs),0).astype(int)
 a,b=np.moveaxis(raw.sum(1,keepdims=True)-raw,3,0)
 n=ok.sum(1,keepdims=True)-ok
 strong=(n>=8)&(a*a>=2*n)&(b*b>=2*n)
 hits=[(n>=8)&(a*a>=4*n)&(b*b<n),strong&(a*b>0),strong&(a*b<0)]
 V=np.sqrt(np.nansum(R**2,axis=2))
 avail=ok&(V[:,:,None]>0)
 x,y=np.moveaxis(np.where(avail[:,:,:,None],obs,0)/np.where(V>0,V,1)[:,:,None,None],3,0)
 D=np.stack([y*y-x*x,2*x*y,y*abs(y),y*y+x*x],3)
 assert (abs(D[:,:,:,:3])<=D[:,:,:,3:]+1e-15).all()
 assert (D[:,:,:,3].sum(2)<=1+1e-14).all()
 prior=np.zeros_like(D)
 prior[1:]=np.cumsum(D[:-1],axis=0)/(22+np.cumsum(avail[:-1],axis=0))[:,:,:,None]
 residual=np.where(avail[:,:,:,None],D-prior,0.)
 out=np.zeros((len(R),17,18))
 eligible=avail.sum(1,keepdims=True)-avail
 for j,gate in enumerate(hits):
  d,i,k=np.where(gate&avail)
  assert (eligible[d,i,k]>0).all()
  group=(residual[:,:,:,j].sum(1)[d,k]-residual[d,i,k,j])/eligible[d,i,k]
  sign=np.sign(b[d,i,k]) if j==2 else np.ones(len(d))
  cols=np.column_stack([np.ones(len(d)),sign*residual[d,i,k,j],sign*prior[d,i,k,j],sign*D[d,i,k,j],residual[d,i,k,3],sign*group])
  np.add.at(out[:,:,6*j:6*j+6],(d,i),cols)
 assert np.isfinite(out).all()
 np.testing.assert_allclose(out[:,:,1::6]+out[:,:,2::6],out[:,:,3::6],atol=1.e-14)
 return out,np.stack([m.sum(2) for m in hits],axis=2)
def query(days,dates,obs,archive):
 X,u=inputs(days,archive)
 sel=~np.isnat(u)
 assert (u[sel]<np.broadcast_to(days[:,None],u.shape)[sel]).all()
 ix,iy=np.where(sel);z=dates.searchsorted(u[sel])
 assert (dates[z]==u[sel]).all()
 scores,nhit=extras(obs[:dates.searchsorted(days[-1])].copy())
 assert np.array_equal(nhit[z,iy],X[ix,iy,2:5])
 buf=np.zeros((*u.shape,18));buf[ix,iy]=scores[z,iy]
 return np.concatenate([X,buf],axis=2),u
def rows_for(seq,j,X,days,F=None,path=None):
 train=[]
 for i,(s,v,e,r) in enumerate(seq):
  q=days.searchsorted(s);ok=X[q,i,14+6*j]>0
  assert (days[q]==s).all()
  ratio=np.zeros_like(r) if F is None else r*path[q,i,1]/F[q,i,RULES.index('FPR'[j]+'C')]
  train.append((s[ok],v[ok],X[q[ok],i,15+6*j:20+6*j],ratio[ok]))
 return train
def regress(mem,beta,c):
 params={}
 for j,t in enumerate('FPR'):
  for k,mode in enumerate('RLGEU'):
   counts,ctr,spread,ds,ids,x,r,w,v=prepare(mem,j,k)
   assert (v<c).all()
   info=dict(n=counts,mean=ctr,spread=spread,days=len(ds),scale=0.,global_slope=0.,err=0.)
   if len(ds)>=22:
    scale=np.sqrt(fsum(w*(x-ctr[ids])**2)/len(ds))
    Z=(x-ctr[ids])/scale
    assert abs(fsum(w*Z*Z)-len(ds))<=1.e-10
    slope,_,err=optimize(Z,w,r)
    assert err<=1.e-9 and np.max(np.abs(Z*slope))<=.5+1e-14
    info.update(scale=scale,global_slope=slope,err=err)
   params[t+mode]=info
 return params
def forecasts(path,X,beta,fit):
 parent,prob=core642.predict(path,X[:,:,:14],beta)
 F=parent.copy();assign={};clips={}
 for j,t in enumerate('FPR'):
  pc=t+'R';base=parent[:,:,RULES.index(pc)]
  for mode in 'RLEGUC':
   rule=t+mode;b=np.zeros_like(base)
   if mode!='C':
    q=fit[rule]
    if q['days']>=22:
     col=X[:,:,15+j*6+'RLGEU'.index(mode)]
     Z=(col-q['mean'])/q['scale']
     b=np.where((q['spread']>1.e-12)&(X[:,:,14+j*6]>0),Z*q['global_slope'],0.)
   clips[rule]=(abs(b)>.5).sum(0)
   b=np.clip(b,-.5,.5)
   assign[rule]=b
   F[:,:,RULES.index(rule)]=base/(1+b)
 assert np.isfinite(F).all() and (F>0).all()
 return F,{t+'R':prob[t+'R'] for t in 'FPR'},assign,clips

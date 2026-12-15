"""Independent K594 algebra, state lookup and convex models; no I/O."""
from math import fsum
import numpy as np
import pandas as pd
from scipy.special import expit
NAMES=tuple('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())
H=(1,5,22);BAD=pd.Timestamp('2015-01-20');START=pd.Timestamp('2014-10-01')
PAIR_I,PAIR_J=np.triu_indices(17,1)

def states(raw,dates):
 dates=pd.DatetimeIndex(dates);n=len(dates)
 B=np.empty((n,17));active=np.zeros((n,17),bool);U=np.zeros((n,17,3));regime=np.full((n,17),-1,int)
 for i,name in enumerate(NAMES):
  p=raw[raw.ticker.eq(name)].sort_values('date');axis=pd.DatetimeIndex(p.date);rv=p.rv.to_numpy(float);jump=p.jump.to_numpy(float)
  for row,date in enumerate(dates):
   stop=int(axis.searchsorted(date,side='left'));past=rv[:stop];good=np.isfinite(past)&(past>0)&~((name=='IRAO')&(axis[:stop]==BAD))
   if not good.any():raise ValueError(('empty positive past',name,date))
   B[row,i]=fsum(past[good])/int(good.sum())
   if stop<22:continue
   ix=slice(stop-22,stop);v=rv[ix];j=jump[ix]
   if not (np.isfinite(v).all() and (v>0).all()) or (name=='IRAO' and (axis[ix]==BAD).any()):continue
   assert np.isfinite(j).all() and (j>=0).all() and (j<=v).all()
   total=fsum(v);m5=fsum(v[-5:])/5;m17=fsum(v[:-5])/17
   B[row,i]=total/22;active[row,i]=True;U[row,i]=[(m5-m17)/(m5+m17),max(v)/total,fsum(j)/total]
   q=[int(x) for x in np.rint(1e12*v)];regime[row,i]=int(17*sum(q[-5:])>5*sum(q[:-5]))
 assert np.isfinite(B).all() and (B>0).all()
 return dict(dates=dates,B=B,active=active,U=U,t=regime)

def labels(raw,dates,h,cut=None,block_end=None,train=True):
 dates=pd.DatetimeIndex(dates);Y=np.full((len(dates),17),np.nan);TP=np.full(Y.shape,np.datetime64('NaT'),dtype='datetime64[ns]')
 for i,name in enumerate(NAMES):
  p=raw[raw.ticker.eq(name)].sort_values('date');axis=pd.DatetimeIndex(p.date);loc=axis.get_indexer(dates)
  good=(loc>=0)&(loc+h<len(axis));rows=np.flatnonzero(good);src=loc[good]+h
  y=p.rv.to_numpy(float)[src];tp=axis.to_numpy()[src];okay=np.isfinite(y)&(y>=0)
  if cut is not None:okay &= tp<np.datetime64(pd.Timestamp(cut))
  if block_end is not None:okay &= (tp<=np.datetime64(pd.Timestamp(block_end)))&(tp>=dates.to_numpy()[0])
  if train and name=='IRAO':okay &= tp!=np.datetime64(BAD)
  rows=rows[okay];Y[rows,i]=y[okay];TP[rows,i]=tp[okay]
 return Y,TP

class Problem:
 def __init__(self,B,U,active,Y,method):
  self.u=np.asarray(U,float);self.O=active&np.isfinite(Y)&(Y>=0);self.r=np.divide(Y,B,out=np.zeros_like(Y),where=self.O)
  self.q=self.O.sum(axis=1);self.method=method;self.dim=17 if U is None else 35
  if U is None:self.u=np.zeros_like(B)
  mask=self.O[:,PAIR_I]&self.O[:,PAIR_J];self.mask=mask
  self.pairs=int(mask.sum());self.count=int(self.O.sum())
  massE=fsum((self.q*(self.q-1)/272).tolist());massM=fsum((self.q/17).tolist())
  if method=='M':self.w=self.O*(massE/massM/17 if massM else 0.)
  elif method=='E':self.w=self.O*((self.q-1)/272)[:,None]
  else:assert method=='P'
  self.pen=np.r_[np.repeat(22/17,17),22,np.repeat(22/17,17)] if self.dim==35 else np.repeat(22/17,17)
 def scores(self,beta):
  f=np.broadcast_to(beta[:17],self.O.shape).copy()
  if self.dim==35:f+=(beta[17]+beta[18:])[None,:]*self.u
  return f
 def value_grad_hess(self,beta,hessian=True):
  f=self.scores(beta);n=len(f);g=np.zeros_like(f);hmat=np.zeros((n,17,17)) if hessian else None
  if self.method=='P':
   d=f[:,PAIR_I]-f[:,PAIR_J];ri=self.r[:,PAIR_I];rj=self.r[:,PAIR_J];mask=self.mask
   w=16/(17*136)
   terms=(ri*np.logaddexp(0.,-d)+rj*np.logaddexp(0.,d))*mask
   objective=w*fsum(terms.ravel())
   edge=w*(rj*expit(d)-ri*expit(-d))*mask
   row=np.arange(n)[:,None];np.add.at(g,(row,PAIR_I[None,:]),edge);np.add.at(g,(row,PAIR_J[None,:]),-edge)
   if hessian:
    e=np.exp(-abs(d));curv=w*(ri+rj)*e/(1+e)**2*mask
    np.add.at(hmat,(row,PAIR_I[None,:],PAIR_I[None,:]),curv);np.add.at(hmat,(row,PAIR_J[None,:],PAIR_J[None,:]),curv)
    np.add.at(hmat,(row,PAIR_I[None,:],PAIR_J[None,:]),-curv);np.add.at(hmat,(row,PAIR_J[None,:],PAIR_I[None,:]),-curv)
  else:
   with np.errstate(over='ignore',invalid='ignore'):
    r=self.r*np.exp(-f)
    terms=self.w*(r+f)
   if not np.isfinite(terms).all():return np.inf,None,None
   objective=fsum(terms.ravel());g=self.w*(1-r)
   if hessian:
    diag=self.w*r;j=np.arange(17);hmat[:,j,j]=diag
  objective+=.5*fsum(self.pen*beta*beta)
  grad=np.r_[[fsum(g[:,i]) for i in range(17)],fsum((g*self.u).ravel()),[fsum(g[:,i]*self.u[:,i]) for i in range(17)]] if self.dim==35 else np.array([fsum(g[:,i]) for i in range(17)])
  grad+=self.pen*beta
  if not hessian:return objective,grad,None
  aa=hmat.sum(axis=0)
  if self.dim==17:hes=aa
  else:
   hu=np.einsum('tij,tj->ti',hmat,self.u,optimize=False)
   ab=hu.sum(axis=0);ad=np.einsum('tij,tj->ij',hmat,self.u,optimize=False)
   bb=fsum((self.u*hu).ravel());bd=(self.u*hu).sum(axis=0);dd=np.einsum('ti,tij,tj->ij',self.u,hmat,self.u,optimize=False)
   hes=np.empty((35,35));hes[:17,:17]=aa;hes[:17,17]=hes[17,:17]=ab;hes[:17,18:]=ad;hes[18:,:17]=ad.T
   hes[17,17]=bb;hes[17,18:]=hes[18:,17]=bd;hes[18:,18:]=dd
  hes+=np.diag(self.pen);return objective,grad,hes
 def solve(self):
  beta=np.zeros(self.dim)
  if self.pairs==0:return beta,0.,0
  best=None
  for iteration in range(150):
   val,g,Hess=self.value_grad_hess(beta);norm=float(np.linalg.norm(g))
   if best is None or norm<best[0]:best=(norm,beta.copy(),iteration)
   if norm<2e-12:return beta,norm,iteration
   step=np.linalg.solve(Hess,g);alpha=1.
   # Near the optimum the gradient, not rounded objective decrease, certifies the step.
   if norm<1e-4:beta-=step;continue
   slope=float(np.dot(g,step))
   for _ in range(60):
    trial=beta-alpha*step;value,_,_=self.value_grad_hess(trial,False)
    if np.isfinite(value) and value<=val-1e-4*alpha*slope:beta=trial;break
    alpha*=.5
   else:break
  norm,beta,it=best
  assert norm<=1e-9,('gradient failure',self.method,norm)
  return beta,norm,it

def issue(state,beta,signal):
 B=state['B'];active=state['active'];f=np.broadcast_to(beta[:17],B.shape).copy()
 if signal!='O':f+=(beta[17]+beta[18:])[None,:]*state['U'][:,:,('A','C','J').index(signal)]
 raw=B.copy();norm=B.copy();valid=active.sum(axis=1)>=2
 raw[active&valid[:,None]]=B[active&valid[:,None]]*np.exp(f[active&valid[:,None]])
 for row in np.flatnonzero(valid):
  a=active[row];Z=fsum(raw[row,a])/fsum(B[row,a]);norm[row,a]=raw[row,a]/Z
  assert abs(fsum(norm[row,a])-fsum(B[row,a]))<=1e-14+1e-10*fsum(B[row,a])
 assert np.isfinite(raw).all() and (raw>0).all() and np.isfinite(norm).all() and (norm>0).all()
 return raw,norm

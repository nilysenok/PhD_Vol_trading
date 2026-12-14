"""Independent K501–503 quarterly nonlinear QLIKE descent; no new author imports."""
from pathlib import Path
from functools import lru_cache
import importlib.util
from decimal import Decimal,localcontext
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked480',Path(__file__).with_name('krugi480_482.py'));old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
source=old.source;metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (498,499,500)};metrics.old.RULES.update(RULES)
APPROVED=set();NUMERICAL=[];STEPS=[];LN2=np.log(2.)
def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS and parent signal'

def prediction(x,b,R,T):
 raw=np.einsum('ij,j->i',x,b);B=np.clip(raw,-LN2,LN2);F=R*np.exp(B)+T
 q=np.divide(F-T,F,out=np.zeros_like(F),where=(raw>-LN2)&(raw<LN2))
 return F,q,B

def derivatives(x,b,R,T,rv,weight,a,k):
 F,q,B=prediction(x,b,R,T);z=rv/F;g=np.einsum('ij,i->j',x,weight*q*(1-z))+k*(b-a)
 H=k*np.eye(3)+np.einsum('ni,nj,n->ij',x,x,weight*z*q*q)
 return g,H,F

def residual_exponential(l):
 """exp(-l)-1+l, stable even when l is much smaller than sqrt(eps)."""
 l=np.asarray(l,dtype=np.longdouble);out=np.expm1(-l)+l;small=abs(l)<np.longdouble('0.001');v=l[small]
 # l^2/2-l^3/6+... ; at |l|<.001 omitted order13 is negligible.
 term=v*v/2;value=term.copy()
 for j in range(3,13):term=term*(-v)/j;value+=term
 out[small]=value;return out

def loss_change_fast(oldF,newF,rv,weight,b,newb,a,k):
 oldF=np.asarray(oldF,dtype=np.longdouble);newF=np.asarray(newF,dtype=np.longdouble);z=np.asarray(rv,dtype=np.longdouble)/oldF
 l=np.log1p((newF-oldF)/oldF);row=z*residual_exponential(l)+(1-z)*l
 d=np.asarray(newb,dtype=np.longdouble)-np.asarray(b,dtype=np.longdouble)
 penalty=np.longdouble(k)/2*np.sum(d*(np.asarray(newb,dtype=np.longdouble)+np.asarray(b,dtype=np.longdouble)-2*np.asarray(a,dtype=np.longdouble)))
 return np.sum(np.asarray(weight,dtype=np.longdouble)*row,dtype=np.longdouble)+penalty

def loss_change(oldF,newF,rv,weight,b,newb,a,k):
 """Decimal60 from exact binary64 inputs, including regularizer difference."""
 with localcontext() as context:
  context.prec=60;D=Decimal.from_float;total=Decimal(0)
  for f,g,v,w in zip(oldF,newF,rv,weight):
   f,g,v,w=(D(float(value)) for value in (f,g,v,w));z=v/f;l=(g/f).ln()
   # Direct difference of QLIKE, independent from fast exponential residual.
   znew=v/g;total+=w*(znew-z-(znew/z).ln())
  total+=D(float(k))/2*sum((D(float(v))-D(float(p)))**2-(D(float(u))-D(float(p)))**2 for u,v,p in zip(b,newb,a))
  return total

def loss_change_model(x,R,T,rv,weight,b,newb,prior,k):
 with localcontext() as ctx:
  ctx.prec=60;D=Decimal.from_float;bound=D(float(LN2));total=Decimal(0)
  bb=[D(float(value)) for value in b];bn=[D(float(value)) for value in newb]
  for xx,r,t,v,w in zip(x,R,T,rv,weight):
   xx=[D(float(value)) for value in xx]
   u=max(-bound,min(bound,sum(xx[j]*bb[j] for j in range(3))));un=max(-bound,min(bound,sum(xx[j]*bn[j] for j in range(3))))
   r,t,v,w=(D(float(value)) for value in (r,t,v,w));f=r*u.exp()+t;fn=r*un.exp()+t;z=v/f;zn=v/fn
   total+=w*(zn-z-(zn/z).ln())
  total+=D(float(k))/2*sum((D(float(v))-D(float(p)))**2-(D(float(u))-D(float(p)))**2 for u,v,p in zip(b,newb,prior))
  return total

def accepted_change(oldF,newF,rv,weight,b,newb,a,k,bound,model=None):
 """Use Decimal whenever a conservative rounding guard can affect Armijo."""
 approximate=loss_change_fast(oldF,newF,rv,weight,b,newb,a,k)
 # Error guard includes potential near-optimum cancellation of row changes.
 relative=(np.asarray(newF)-np.asarray(oldF))/np.asarray(oldF)
 scale=float(np.sum(abs(np.asarray(weight)*(np.asarray(rv)/np.asarray(oldF)+1)*relative)))
 penalty=float(k)*float(np.sum(abs((np.asarray(newb)-b)*(np.asarray(newb)+b-2*a))))/2
 guard=128*np.finfo(float).eps*(scale+penalty+abs(float(bound)))
 if abs(float(approximate)-float(bound))<=guard or np.max(abs(relative),initial=0.)<1e-6:
  exact=loss_change(oldF,newF,rv,weight,b,newb,a,k) if model is None else loss_change_model(*model,rv,weight,b,newb,a,k)
  return exact<=Decimal.from_float(float(bound)),float(exact)
 return approximate<=bound,float(approximate)

def fit(x,R,T,rv,weight,a,k,iterations,trace=None):
 x=np.asarray(x,float);R=np.asarray(R,float);T=np.asarray(T,float);rv=np.asarray(rv,float);weight=np.asarray(weight,float);a=np.asarray(a,float);b=a.copy()
 if len(x)==0:return b
 for iteration in range(iterations):
  g,H,F=derivatives(x,b,R,T,rv,weight,a,k);d=-np.linalg.solve(H,g)
  if np.max(abs(d))<=1e-8:break
  accepted=False
  for j in range(17):
   step=2.**(-j);candidate=b+step*d;newF=prediction(x,candidate,R,T)[0]
   bound=np.longdouble(step)*np.sum(np.asarray(g,np.longdouble)*np.asarray(d,np.longdouble))/4
   accepted_trial,change=accepted_change(F,newF,rv,weight,b,candidate,a,k,bound,model=(x,R,T))
   if accepted_trial:
    if trace is not None:trace.append(dict(iteration=iteration,j=j,change=float(change),bound=float(bound),direction=float(g@d)))
    b=candidate;accepted=True;break
  if not accepted:break
 return b

def market_weights(tickers):
 values,ix,count=np.unique(tickers,return_inverse=True,return_counts=True)
 return len(tickers)/(len(values)*count[ix]) if len(tickers) else np.empty(0)

def regression(p,x,n,k):
 assert n in RULES;x=np.asarray(x,float);R=(p.C*p.M*(p.w*p.f_harj+(1-p.w)*p.L)).to_numpy();T=(p.C*p.D).to_numpy();rv=p.rv.to_numpy();tp=p.tp.to_numpy();ticker=p.ticker.to_numpy();betas=np.zeros_like(x)
 quarter=p.date.dt.to_period('Q');starts=quarter.dt.start_time
 for start,ix in p.groupby(starts,sort=True).indices.items():
  history=tp<np.datetime64(start);indices=np.asarray(ix);common=fit(x[history],R[history],T[history],rv[history],market_weights(ticker[history]),np.zeros(3),17,1 if n==498 else 6)
  for paper in np.unique(ticker[indices]):
   query=indices[ticker[indices]==paper];local=history&(ticker==paper)
   beta=fit(x[local],R[local],T[local],rv[local],np.ones(local.sum()),common,k,6 if n==500 else 1);betas[query]=beta
 B=np.clip(np.einsum('ij,ij->i',x,betas),-LN2,LN2);return B,betas

@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=source.stream(period,h);own,_,_=old.design(base)
 # Registered binary64 inputs: compare our original480 algebra before using frozen values.
 frozen=pd.read_parquet(DATA/f'krug_480/H480_P22_{period}_h{h}.parquet',columns=['ticker','date','tp','x1','x2','x3'])
 pd.testing.assert_frame_equal(base[['ticker','date','tp']].reset_index(drop=True),frozen[['ticker','date','tp']].reset_index(drop=True),check_exact=True)
 x=frozen[['x1','x2','x3']].to_numpy();np.testing.assert_allclose(own,x,rtol=1e-12,atol=1e-14);out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=regression(base,x,n,int(rule[1:]));p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,rows=len(p),max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(p[name]-saved[name]).max())))
  out[rule]=p
 return out

def channels(n):
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14);print('PASS CHANNELS',n,flush=True)

def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame(source.MANIFEST).to_csv(ROOT/f'proverka/INPUTS{n}_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/DESCENT_NUMERICS_{n}.csv',index=False)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)

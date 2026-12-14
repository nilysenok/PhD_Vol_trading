"""Localize registered499 precision failure at its first differing quarter."""
import krugi498_500 as a
from decimal import Decimal,localcontext
import numpy as np
import pandas as pd

def model_change(x,R,T,rv,weight,b,newb,prior,k):
 with localcontext() as ctx:
  ctx.prec=60;D=Decimal.from_float;bound=D(float(a.LN2));total=Decimal(0)
  for xx,r,t,v,w in zip(x,R,T,rv,weight):
   xx=[D(float(value)) for value in xx];bb=[D(float(value)) for value in b];bn=[D(float(value)) for value in newb]
   u=max(-bound,min(bound,sum(xx[j]*bb[j] for j in range(3))));un=max(-bound,min(bound,sum(xx[j]*bn[j] for j in range(3))))
   r,t,v,w=(D(float(value)) for value in (r,t,v,w));f=r*u.exp()+t;fn=r*un.exp()+t;z=v/f;zn=v/fn
   total+=w*(zn-z-(zn/z).ln())
  total+=D(float(k))/2*sum((D(float(v))-D(float(p)))**2-(D(float(u))-D(float(p)))**2 for u,v,p in zip(b,newb,prior))
  return total
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--h',type=int,default=1);parser.add_argument('--cut',default='2022-04-01');args=parser.parse_args()
 p=a.source.stream('full',args.h);x=pd.read_parquet(a.DATA/f'krug_480/H480_P22_full_h{args.h}.parquet',columns=['x1','x2','x3']).to_numpy();mask=p.tp.lt(args.cut).to_numpy();x=x[mask];R=(p.C*p.M*(p.w*p.f_harj+(1-p.w)*p.L)).to_numpy()[mask];T=(p.C*p.D).to_numpy()[mask];rv=p.rv.to_numpy()[mask];w=a.market_weights(p.ticker.to_numpy()[mask]);prior=np.zeros(3);b=prior.copy()
 for iteration in range(4):
  g,H,F=a.derivatives(x,b,R,T,rv,w,prior,17);d=-np.linalg.solve(H,g)
  print('ITER',iteration,'b',repr(b),'d',repr(d),'gdotd',g@d,flush=True)
  for j in range(2 if iteration==3 else 1):
   candidate=b+2.**(-j)*d;newF=a.prediction(x,candidate,R,T)[0];bound=2.**(-j)*(g@d)/4
   exact=model_change(x,R,T,rv,w,b,candidate,prior,17);rounded=a.loss_change(F,newF,rv,w,b,candidate,prior,17)
   print('j',j,'bound',repr(bound),'Decimal_model',exact,'Decimal_rounded_F',rounded,'model_accept',exact<=Decimal.from_float(float(bound)),flush=True)
  b=b+d

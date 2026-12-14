"""Independent K303–305 state-conditional direct QLIKE votes."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked216',Path(__file__).with_name('krugi216_218.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (300,301,302)}
metrics.old.RULES.update(RULES)

def vote(history,n):
 FL=history.C*(history.M*history.L+history.D)
 FK=history.C*(history.M*history.f_harj+history.D)
 rL=history.rv/FL;rK=history.rv/FK
 lL=rL-np.log(rL)-1;lK=rK-np.log(rK)-1;z=(lL-lK).to_numpy()
 if n==300:return np.sign(z)
 if n==301:return np.tanh(z)
 assert n==302
 denominator=(lL+lK).to_numpy()
 return np.divide(z,denominator,out=np.zeros(len(z)),where=denominator!=0)


def lookup(frame,dates):
 if frame.empty:return np.zeros((len(dates),2))
 sums=frame.groupby('tp')[['g','H']].sum().cumsum();pos=sums.index.searchsorted(dates,side='left')
 return np.vstack([np.zeros((1,2)),sums.to_numpy()])[pos]

def update(history,query,n,k):
 v=vote(history,n)
 t=pd.DataFrame({'ticker':history.ticker.to_numpy(),'tp':history.tp.to_numpy(),'group':history.state.to_numpy(int),'g':v,'H':np.ones(len(history))})
 S=query.state.to_numpy(int);d=np.zeros(len(query));u=np.zeros(len(query))
 for group in np.unique(S):
  indices=np.flatnonzero(S==group);eligible=t.loc[t.group.eq(group)]
  summed=lookup(eligible,query.iloc[indices].date);d[indices]=summed[:,0]/(17+summed[:,1])
  for ticker in query.iloc[indices].ticker.unique():
   ix=indices[query.iloc[indices].ticker.to_numpy()==ticker]
   local=lookup(eligible.loc[eligible.ticker.eq(ticker)],query.iloc[ix].date)
   u[ix]=(local[:,0]+k*d[ix])/(k+local[:,1])
 w=query.w.to_numpy();W=w+np.maximum(u,0)*(1-w)+np.minimum(u,0)*w
 assert np.isfinite(W).all() and (W>=-1e-14).all() and (W<=1+1e-14).all()
 return d,u,W


def forecast(p,W):
 W=np.asarray(W,float)
 return p.C*(p.M*(W*p.f_harj+(1-W)*p.L)+p.D)

def forecasts(period,h,n):
 base=old.frozen(period,h).copy();out={}
 frozen=pd.read_parquet(DATA/f'krug_152/{BASE}_{period}_h{h}.parquet')
 pd.testing.assert_frame_equal(base[['ticker','date','tp','rv']],frozen[['ticker','date','tp','rv']],check_exact=True)
 # Card's inputs are frozen152; verify independent reconstruction first,
 # then preserve the exact stored floating-point inputs of the closed layer.
 for col in ('C','M','L','w','D','state','f_harj',BASE):
  np.testing.assert_allclose(base[col],frozen[col],rtol=1e-12,atol=1e-14)
  base[col]=frozen[col].to_numpy()
 for rule in RULES[n]:
  p=base.copy();p['deltaM'],p['deltaI'],p['Wnew']=update(base,base,n,int(rule[1:]))
  p[f'H{n}_{rule}']=forecast(p,p.Wnew.to_numpy());same=p.Wnew.eq(p.w);p.loc[same,f'H{n}_{rule}']=p.loc[same,BASE];out[rule]=p
 return out

def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'deltaM','deltaI','Wnew'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
 for n in args.n or RULES:audit(n,not args.no_benchmarks)

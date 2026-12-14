"""Independent K318–320 continuous, frequency and positive jump size hierarchy."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked216',Path(__file__).with_name('krugi216_218.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
q=importlib.util.spec_from_file_location('checked66labels',Path(__file__).with_name('krugi66_71.py'))
labels=importlib.util.module_from_spec(q);q.loader.exec_module(labels);LABEL_PATH=labels.prev.PRICE
RULES={n:('P5','P22','P63') for n in (315,316,317)}
metrics.old.RULES.update(RULES)

def label_source(end):
 return pd.read_parquet(LABEL_PATH,columns=['ticker','date','rv','jump'],filters=[('date','<=',pd.Timestamp(end))])


def lookup(frame,dates):
 if frame.empty:return np.zeros((len(dates),2))
 cumulative=frame.groupby('tp')[['sum','count']].sum().cumsum()
 pos=cumulative.index.searchsorted(dates,side='left')
 return np.vstack([np.zeros((1,2)),cumulative.to_numpy()])[pos]


def estimate(history,y,hgroup,query,qgroup,k,prior,mask=None):
 valid=np.ones(len(history),dtype=bool) if mask is None else mask
 table=pd.DataFrame({'ticker':history.ticker.to_numpy()[valid],'tp':history.tp.to_numpy()[valid],
    'group':np.asarray(hgroup)[valid],'sum':np.asarray(y)[valid],'count':np.ones(valid.sum())})
 global_values=lookup(table,query.date)
 A=(global_values[:,0]+17*prior)/(global_values[:,1]+17)
 U=np.empty(len(query))
 for group in np.unique(qgroup):
  ix=np.flatnonzero(qgroup==group);group_history=table.loc[table.group.eq(group)]
  values=lookup(group_history,query.iloc[ix].date)
  G=(values[:,0]+17*A[ix])/(values[:,1]+17)
  for ticker in query.iloc[ix].ticker.unique():
   at=np.flatnonzero(query.iloc[ix].ticker.to_numpy()==ticker);rows=ix[at]
   values=lookup(group_history.loc[group_history.ticker.eq(ticker)],query.iloc[rows].date)
   U[rows]=(values[:,0]+k*G[at])/(values[:,1]+k)
 return U


def stress(raw,query):
 p=raw.copy();finite=np.isfinite(p[['rv','jump']]).all(axis=1)
 p['finite']=finite;p['event']=p.rv.gt(0)&p.jump.ge(p.rv/2)
 daily=p.groupby('date').agg(total=('ticker','nunique'),finite=('finite','sum'),events=('event','sum'))
 daily=daily.loc[daily.total.eq(17)&daily.finite.eq(17)]
 count=daily.events.to_numpy();states=np.select([count==0,count==1,count<=5],[0,1,2],default=3)
 pos=daily.index.searchsorted(query.date,side='left')
 return np.r_[4,states][pos]


def groups(base,n,raw=None):
 state=base.state.to_numpy(int)
 if n==315:return state&1,state&3,state&2
 if n==317:return state&3,state,state&4
 assert n==316
 T=stress(raw,base);return T,4*T+(state&3),T


def mechanisms(base,jump,n,k,raw=None):
 F=base[BASE].to_numpy();c=(base.rv.to_numpy()-jump)/F;z=(jump>0).astype(float);size=jump/F
 gs=groups(base,n,raw);zero=np.zeros(len(base),dtype=int);out=[]
 for y,g,prior,mask in zip((c,z,size),gs,(1.,0.,0.),(None,None,z>0)):
  out.append(estimate(base,y,g,base,g,k,prior,mask))
 unconditional=[]
 for y,prior,mask in zip((c,z,size),(1.,0.,0.),(None,None,z>0)):
  unconditional.append(estimate(base,y,zero,base,zero,k,prior,mask))
 return gs,out,unconditional


def forecast(p,W):
 W=np.asarray(W,float)
 return p.C*(p.M*(W*p.f_harj+(1-W)*p.L)+p.D)

def forecasts(period,h,n):
 base=old.frozen(period,h).copy();out={}
 frozen=pd.read_parquet(DATA/f'krug_152/{BASE}_{period}_h{h}.parquet')
 pd.testing.assert_frame_equal(base[['ticker','date','tp','rv']],frozen[['ticker','date','tp','rv']],check_exact=True)
 for col in ('C','M','L','w','D','state','f_harj',BASE):
  np.testing.assert_allclose(base[col],frozen[col],rtol=1e-12,atol=1e-14);base[col]=frozen[col].to_numpy()
 end=max(base.date.max(),base.tp.max());assert end<=pd.Timestamp('2026-02-03')
 raw=label_source(end);assert raw.date.le(end).all()
 linked=base[['ticker','tp','rv']].merge(raw.rename(columns={'date':'tp','rv':'raw_rv'}),on=['ticker','tp'],how='left',validate='one_to_one')
 np.testing.assert_allclose(linked.rv,linked.raw_rv,rtol=1e-12,atol=1e-14)
 jump=linked.jump.to_numpy();assert np.isfinite(jump).all() and (jump>=0).all() and (jump<=base.rv).all()
 for rule in RULES[n]:
  p=base.copy();gs,values,unconditional=mechanisms(base,jump,n,int(rule[1:]),raw)
  p[['gC','gP','gS']]=np.column_stack(gs)
  p[['normal','prob','sizeJ']]=np.column_stack(values)
  p[['normal0','prob0','sizeJ0']]=np.column_stack(unconditional)
  R=p.normal+p.prob*p.sizeJ;R0=p.normal0+p.prob0*p.sizeJ0
  assert R.gt(0).all() and R0.gt(0).all()
  p['B']=np.clip(np.log(R/R0),-np.log(2),np.log(2))
  p[f'H{n}_{rule}']=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(p.B)+p.D)
  out[rule]=p
 return out


def channels(n):
 p=forecasts('T2019',22,n)['P22']
 parts=np.column_stack([p.normal-p.normal0,(p.prob-p.prob0)*(p.sizeJ+p.sizeJ0)/2,(p.sizeJ-p.sizeJ0)*(p.prob+p.prob0)/2])
 delta=(p.normal+p.prob*p.sizeJ)-(p.normal0+p.prob0*p.sizeJ0)
 np.testing.assert_allclose(parts.sum(axis=1),delta,rtol=1e-12,atol=1e-14)
 path=ROOT/f'deep_{n}/CHANNELS.csv';stored=pd.read_csv(path)
 assert stored.channel.tolist()==['normal','prob','sizeJ']
 np.testing.assert_allclose(stored.mean_abs.to_numpy(),np.abs(parts).mean(axis=0),rtol=1e-12,atol=1e-14)
 print('PASS CHANNELS',n,'normal,prob,sizeJ mean_abs and symmetric sum',flush=True)


def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'normal','prob','sizeJ','normal0','prob0','sizeJ0','B','gC','gP','gS'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
 for n in args.n or RULES:audit(n,not args.no_benchmarks);channels(n)

"""Independent K390–392 multiscale phase groups and unclipped three-moment mechanisms."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked216',Path(__file__).with_name('krugi216_218.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
q=importlib.util.spec_from_file_location('checked66labels',Path(__file__).with_name('krugi66_71.py'))
labels=importlib.util.module_from_spec(q);q.loader.exec_module(labels);LABEL_PATH=labels.prev.PRICE
RULES={n:('P5','P22','P63') for n in (387,388,389)}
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


def phase_state(query,h,data):
 phase=np.full(len(query),8,dtype=int);source=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  g=data.get(ticker)
  if g is None or g.empty:continue
  means=g[['D1','D2','D3']].rolling(h,min_periods=h).mean().to_numpy();dates=g.index.to_numpy()
  pos=np.searchsorted(dates,query.iloc[ix].date.to_numpy(),side='left')-1
  valid=pos>=0;rows=ix[valid];at=pos[valid];source[rows]=dates[at]
  good=np.isfinite(means[at]).all(axis=1)&((query.iloc[rows].date.to_numpy()-dates[at])/np.timedelta64(1,'D')<=7)
  phase[rows[good]]=np.sum((means[at[good]]>1e-12)*np.array([1,2,4]),axis=1)
 return phase,source


def groups(base,n,raw=None):
 phase=base.phase.to_numpy(int)
 return phase,phase,phase


from functools import lru_cache
spec=importlib.util.spec_from_file_location('checked381contrasts',Path(__file__).with_name('krugi381_383.py'))
phase_source=importlib.util.module_from_spec(spec);spec.loader.exec_module(phase_source)


@lru_cache(None)
def phase_history(period,n):
 phase_source.APPROVED=True
 return phase_source.history(period,n-6)


def log_channels(p):
 T0=(p.normal0+p.prob0*p.sizeJ0).to_numpy();T1=(p.normal+p.prob0*p.sizeJ0).to_numpy()
 T2=(p.normal+p.prob*p.sizeJ0).to_numpy();T3=(p.normal+p.prob*p.sizeJ).to_numpy()
 assert np.isfinite(np.column_stack([T0,T1,T2,T3])).all() and (np.column_stack([T0,T1,T2,T3])>0).all()
 x=np.column_stack([np.log(T1/T0),np.log(T2/T1),np.log(T3/T2)])
 equal=T3==T0;x[equal,2]=-(x[equal,0]+x[equal,1])
 np.testing.assert_array_equal(x[equal,0]+x[equal,1]+x[equal,2],np.zeros(equal.sum()))
 direct=np.log(T3/T0);np.testing.assert_allclose(x.sum(axis=1),direct,rtol=1e-12,atol=1e-14)
 return x,np.clip(direct,-np.log(2),np.log(2))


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
 base['phase'],source=phase_state(base,h,phase_history(period,n))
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
  x,p['B']=log_channels(p);p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=1.;p['source_date']=source
  p[f'H{n}_{rule}']=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(p.B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/H{n}_{rule}_{period}_h{h}.parquet',columns=['source_date'])
  pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  out[rule]=p
 return out


def channels(n):
 stored=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv');assert len(stored)==9
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22'];row=stored.loc[stored.h.eq(h)]
  assert row.channel.tolist()==['x1','x2','x3']
  x=p[['x1','x2','x3']].to_numpy();b=p[['b1','b2','b3']].to_numpy()
  np.testing.assert_allclose(row.mean_x.to_numpy(),np.abs(x).mean(axis=0),rtol=1e-12,atol=1e-14)
  np.testing.assert_allclose(row.mean_abs.to_numpy(),np.abs(x*b).mean(axis=0),rtol=1e-12,atol=1e-14)
 print('PASS CHANNELS',n,'all3h mean|x|/mean|x*b|,fixed b=1,direct log-ratio B',flush=True)


def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','normal','prob','sizeJ','normal0','prob0','sizeJ0','B','gC','gP','gS'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
 for n in args.n or RULES:
  assert (ROOT/f'krug_{n}/REZ.csv').exists(),'No evaluation before published REZ'
  audit(n,not args.no_benchmarks);channels(n)

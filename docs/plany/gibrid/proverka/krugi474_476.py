"""Independent K477–479 equal-sign/other-sign RVI lead-lag controls."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
previous=load('krugi468_470');inventory=load('rvi470_audit');source=previous.base_source
metrics,core,ROOT,DATA,BASE=previous.metrics,previous.core,previous.ROOT,previous.DATA,previous.BASE
RULES={n:('P5','P22','P63') for n in (474,475,476)};metrics.old.RULES.update(RULES)
APPROVED=set();MANIFEST=[];NUMERICAL=[]
def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'

def variance50(z):
 z=np.asarray(z,float);assert z.ndim==2 and z.shape[1]==50 and np.isfinite(z).all()
 triples=np.stack([abs(z[:,:-2]),abs(z[:,1:-1]),abs(z[:,2:])],axis=2)
 return np.pi/(6-4*np.sqrt(3)+np.pi)*np.mean(np.median(triples,axis=2)**2,axis=1)

def mapping(n):
 if n==474:i=np.arange(1,51);j=i
 elif n==475:i=np.arange(2,51);j=i-1
 else:
  assert n==476;i=np.arange(1,50);j=i+1
 return i,j-1


def moments(r,L,z,W,n):
 r=np.asarray(r);z=np.asarray(z);assert r.shape[1]==51 and z.shape==(50,)
 square=r*r;J=square>np.asarray(L)[:,None];count=J.sum(axis=0);i,j=mapping(n)
 strong=z[j]**2>9*W;chosen=J[:,i]&strong[None,:];excess=np.where(chosen,square[:,i]-np.asarray(L)[:,None],0.)
 sign=r[:,i]*z[j][None,:]
 C=np.minimum(square,np.asarray(L)[:,None]).sum(axis=1)
 opposite=np.where(sign<0,excess,0.).sum(axis=1);same=np.where(sign>0,excess,0.).sum(axis=1);shared=np.where(count[i][None,:]>=2,excess,0.).sum(axis=1)
 return np.column_stack([C,opposite,same,shared])

def daily(stocks,rvigrid,n,universe=previous.old.bars.TICKERS):
 p=stocks.copy();assert not p.duplicated(['ticker','timestamp']).any();p['date']=p.timestamp.dt.normalize();p['minute']=(p.timestamp-p.date).dt.total_seconds()/60;assert np.isin(p.minute,np.arange(600,1101,10)).all();rows=[]
 zall=np.log(rvigrid.to_numpy()[:,1:]/rvigrid.to_numpy()[:,:-1]);Wall=variance50(zall);pos={date:i for i,date in enumerate(rvigrid.index)}
 for date,block in p.groupby('date',sort=True):
  i=pos.get(date)
  if i is None or Wall[i]==0:continue
  grid=block.pivot(index='ticker',columns='minute',values='r').reindex(index=list(universe),columns=np.arange(600,1101,10));grid=grid.loc[np.isfinite(grid).all(axis=1)]
  if len(grid)<13:continue
  r=np.ascontiguousarray(grid.to_numpy());V=previous.variance(r);good=V>0
  if good.sum()<13:continue
  values=moments(r[good],9*V[good],zall[i],Wall[i],n);out=pd.DataFrame(values,columns=['Cday','E1','E2','E3']);out['date']=date;out['ticker']=grid.index.to_numpy()[good];rows.append(out)
 return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=['ticker','date','Cday','E1','E2','E3'])

def contrast(short,long):
 E=short[:,1:].mean(axis=0);reference=long[:,1:].mean(axis=0);C=long[:,0].mean();den=E+reference+C
 return np.divide(E-reference,den,out=np.zeros(3),where=den>0)

def query_features(query,data,h):
 x=np.zeros((len(query),3));observed=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  p=data.loc[data.ticker.eq(ticker)].sort_values('date');v=np.ascontiguousarray(p[['Cday','E1','E2','E3']].to_numpy());positions=p.date.searchsorted(query.iloc[ix].date,side='left')
  for i,pos in zip(ix,positions):
   if pos<h+63:continue
   day=p.date.iloc[pos-1];observed[i]=day.to_datetime64();assert day<query.date.iloc[i]
   if (query.date.iloc[i]-day).days>7:continue
   x[i]=contrast(v[pos-h:pos],v[pos-h-63:pos-h])
 return x,observed

@lru_cache(None)
def rvi(period):
 end=previous.old.bars.ENDS[period];stop=pd.Timestamp(end)+pd.Timedelta(days=1)
 raw=pq.read_table(inventory.ARCHIVE,columns=['begin','end','close'],filters=[('begin','>=','2014-01-01'),('begin','<',stop.strftime('%Y-%m-%d'))]).to_pandas();assert pd.to_datetime(raw.begin).ge('2014-01-01').all() and pd.to_datetime(raw.begin).lt(stop).all()
 own=inventory.inspect(raw);mapping=dict(raw_bars='raw',grid_bars='grid',valid_end_bars='usable',full_days='full',unchanged_pairs='same',all_pairs='pairs');stored=pd.read_csv(ROOT/'rvi470/INVENTORY.csv').set_index('end').loc[str(end)]
 for key,value in own.items():assert value==stored[mapping.get(key,key)],key
 b=raw.copy();b['begin']=pd.to_datetime(b.begin);b['end']=pd.to_datetime(b.end);b['date']=b.begin.dt.normalize();b['offset']=b.begin-b.date;b=b.loc[b.offset.isin(inventory.GRID)&b.end.lt(b.begin+pd.Timedelta(minutes=10))]
 grid=b.pivot(index='date',columns='offset',values='close').reindex(columns=inventory.GRID).sort_index().dropna();assert len(grid)==own['full_days'];MANIFEST.append(dict(period=period,**own));return grid

@lru_cache(None)
def history(period,n):
 require_gate(n);return daily(previous.old.raw(period),rvi(period),n)

@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=source.stream(period,h);x,date=query_features(base,history(period,n),h);fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=source.slopes.regression(fit,x,int(rule[1:]));p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  if n in (475,476):
   reference=pd.read_parquet(DATA/f'krug_474/H474_{rule}_{period}_h{h}.parquet');pd.testing.assert_series_equal(saved.source_date,reference.source_date,check_names=False,check_exact=True)
  pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,rows=len(p),max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dforecast=float(abs(p[name]-saved[name]).max())))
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
 channels(n);pd.DataFrame(MANIFEST).to_csv(ROOT/f'proverka/RVI{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame(previous.old.MANIFEST).to_csv(ROOT/f'proverka/BAR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/RVI_NUMERICS_{n}.csv',index=False)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)

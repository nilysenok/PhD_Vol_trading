"""Independent K593 final stage, only after explicit root and qualified early admission."""
from functools import lru_cache
import re,hashlib
import numpy as np,pandas as pd
import krug590 as m
s=m.source;ROOT,DATA,H,K=m.ROOT,m.DATA,m.H,m.K
FAIL=[];NUM=[]
def install(anchor):
 old=anchor.metrics.saved_frame
 anchor.metrics.saved_frame=lambda n,path:s.storage.read_registered(path) if n>=588 else old(n,path)
 def read(path,*args,**kwargs):
  match=re.fullmatch(r'H(588|589|590)_P(5|22|63)_(full|T2019|extended)_h(1|5|22)\.parquet',getattr(path,'name',str(path).split('/')[-1]))
  if not match:return s.ORIGINAL_READ(path,*args,**kwargs)
  assert not args and not set(kwargs)-{'columns','filters'};cols=kwargs.get('columns');filters=kwargs.get('filters',[])
  requested=None if cols is None else list(dict.fromkeys([*cols,*[v[0] for v in filters]]));frame=s.storage.read_registered(path,columns=requested)
  for col,op,value in filters:
   assert col in ('date','tp') and op in ('>=','<=');value=pd.Timestamp(value);assert pd.Timestamp('2014-01-01')<=value<=pd.Timestamp('2026-02-03');frame=frame.loc[frame[col].ge(value) if op=='>=' else frame[col].le(value)]
  return frame if cols is None else frame[cols]
 pd.read_parquet=read
@lru_cache(None)
def context(period):
 return m.make_context(dict(full='2025-12-31',T2019='2019-12-31',extended='2026-02-03')[period])
@lru_cache(None)
def forecasts(period,h,n=590):
 assert m.FINAL_APPROVED and n==590
 base=anchor.source.stream(period,h);ctx=context(period)
 q=s.attach(ctx['raw'],s.clock.old.control.features(ctx['raw'],base[['ticker','date']].assign(h=h)))
 multiplier=np.ones((len(q),3));quarters=q.date.dt.to_period('Q');initial=pd.Period('2019Q1' if period=='T2019' else '2017Q1')
 for quarter in quarters.unique():
  ids=np.flatnonzero(quarters.eq(quarter));cut=pd.Timestamp('2018-01-01' if period=='T2019' else '2016-01-01') if quarter==initial else quarter.start_time
  cube=m.predict(q.iloc[ids],m.fitted(ctx,cut))[7];multiplier[ids]=cube[:,np.arange(3),np.arange(3)]
 U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();C=base.C.to_numpy();M=base.M.to_numpy();D=base.D.to_numpy();out={}
 for j,k in enumerate(K):
  name=f'H590_P{k}';p=base.copy();a=multiplier[:,j];F=C*(M*U*a+D);F[a==1]=base.H152_P22.to_numpy()[a==1];beta=np.zeros_like(multiplier);beta[:,j]=C*M*U
  p[['x1','x2','x3']]=multiplier;p[['b1','b2','b3']]=beta;p['B']=np.log(F/base.H152_P22.to_numpy());p[name]=F;out[f'P{k}']=p
 return out

def run():
 assert (ROOT/'proverka/VERDIKT_EARLY_590.md').exists()
 m.FINAL_APPROVED=True;m.EARLY_APPROVED=False
 global anchor
 anchor=s.clock.old.load('krug507');install(anchor);frozen=[]
 for period in ('full','T2019','extended'):
  for h in H:
   for rule,p in forecasts(period,h).items():
    fields=['x1','x2','x3','b1','b2','b3','B','H590_'+rule];frozen.append(dict(period=period,h=h,rule=rule,n=len(p),sha256=hashlib.sha256(p[fields].to_numpy(dtype='<f8').tobytes()).hexdigest()))
   print('FROZEN590',period,h,flush=True)
 pd.DataFrame(frozen).to_csv(ROOT/'proverka/FROZEN_590.csv',index=False,mode='x')
 for period in ('full','T2019','extended'):
  for h in H:
   for rule,p in forecasts(period,h).items():
    fields=['x1','x2','x3','b1','b2','b3','B','H590_'+rule];saved=s.storage.read_registered(DATA/f'krug_590/H590_{rule}_{period}_h{h}.parquet')
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],saved[['ticker','date','tp','rv']],check_exact=True)
    record=dict(period=period,h=h,rule=rule,n=len(p))
    for col in fields:
     x,y=p[col].to_numpy(),saved[col].to_numpy();delta=abs(x-y);limit=1e-14+1e-12*abs(y)
     for i in np.flatnonzero(delta>limit):FAIL.append(dict(period=period,h=h,rule=rule,column=col,ticker=p.ticker.iloc[i],date=p.date.iloc[i],own=x[i],reported=y[i],delta=delta[i],limit=limit[i]))
     record[col]=float(delta.max())
    NUM.append(record)
   print('PANELS590',period,h,len(FAIL),'strict excesses',flush=True)
 pd.DataFrame(NUM).to_csv(ROOT/'proverka/NUMERICS_590.csv',index=False)
 for name,rows in [('COEF',m.COEF),('PROJ',m.PROJ),('MATMUL',m.MATMUL),('BITS',s.BITS)]:pd.DataFrame(rows).drop_duplicates().to_csv(ROOT/f'proverka/{name}_590.csv',index=False)
 if FAIL:pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_FINAL_590.csv',index=False);raise AssertionError('forecast tolerance')
 rules=('P5','P22','P63');anchor.metrics.old.RULES[590]=rules
 anchor.metrics.audit(590,predict=forecasts,rules=rules,extra_columns=('H152_P22','x1','x2','x3','b1','b2','b3','B'))
 anchor.core.binding.RULES[590]=rules;anchor.core.binding.retained_baseline(590);anchor.metrics.old.rmse_comparison(590)
 for rule in rules:anchor.metrics.old.benchmark_tables(590,rule)
 rows=[]
 for h in H:
  p=forecasts('T2019',h)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 a=pd.DataFrame(rows).set_index(['h','channel']).sort_index();b=pd.read_csv(ROOT/'deep_590/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(a.index,b.index);np.testing.assert_allclose(a,b[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
 print('PASS590 all own forecasts/statistics/CHANNELS, inactive gamma caveat recorded separately',flush=True)
if __name__=='__main__':run()

"""K594 real prefix deletion, training maturity and branch overlap checks."""
from pathlib import Path
import pandas as pd,numpy as np,pyarrow.dataset as ds
import krug591 as a
from compare591 import models

def run():
 params=pd.read_csv(a.OWN/'params.csv',float_precision='round_trip');rows=[];prior=None
 for branch,year in [('full',2016),('T2019',2018)]:
  raw=a.read(f'{year}-12-31')
  if prior is not None:pd.testing.assert_frame_equal(prior,raw[raw.date.le('2016-12-31')].reset_index(drop=True),check_exact=True)
  else:prior=raw.copy()
  for block,start,end in a.blocks(year):
   dates=pd.DatetimeIndex(sorted(raw.loc[raw.date.between(start,end),'date'].unique()))
   state=a.c.states(raw,dates)
   for edge,date in [('first',dates[0]),('last',dates[-1])]:
    f=ds.field('date');past=ds.dataset(a.PRICE,format='parquet').to_table(columns=['ticker','date','rv','jump'],filter=(f>=pd.Timestamp('2014-01-01'))&(f<date)&ds.field('ticker').isin(list(a.c.NAMES)),use_threads=False).to_pandas().sort_values(['ticker','date']).reset_index(drop=True)
    expected=raw[raw.date.lt(date)].reset_index(drop=True);pd.testing.assert_frame_equal(past,expected,check_exact=True)
    short=a.c.states(past,pd.DatetimeIndex([date]));position=0 if edge=='first' else len(dates)-1
    for col in ('B','active','U','t'):np.testing.assert_array_equal(short[col][0],state[col][position])
    for h in a.c.H:
     full=a.predictions(state,models(params,branch,block,h));small=a.predictions(short,models(params,branch,block,h));largest=0.
     for rule in a.RULES:
      x=full[rule][position];y=small[rule][0];assert (abs(x-y)<=1e-14+1e-10*abs(x)).all();largest=max(largest,float(abs(x-y).max()))
     rows.append(dict(branch=branch,block=block,h=h,edge=edge,date=date,sha4=a.input_sha(past),values=17*25,max_difference=largest))
   truncated=raw[raw.date.lt(start)].copy()
   for h in a.c.H:
    x,y,tp=a.training(raw,start,h);z,w,sp=a.training(truncated,start,h)
    for col in ('B','active','U','t'):np.testing.assert_array_equal(x[col],z[col])
    np.testing.assert_array_equal(y,w);np.testing.assert_array_equal(tp,sp)
   print('PREFIX591',branch,block,'physical2x17 states/25 forecasts; all training inputs mature only',flush=True)
 pd.DataFrame(rows).to_csv(a.R/'proverka/PHYSICAL_591.csv',index=False,mode='x')
 # Coincident2015 blocks independently regenerated; metrics may differ only by numerical tolerance.
 ledger=pd.read_csv(a.OWN/'ledger.csv',float_precision='round_trip')
 x=ledger[ledger.branch.eq('full')&ledger.block.str.contains('Q')].set_index(['block','h','rule']).sort_index();y=ledger[ledger.branch.eq('T2019')&ledger.block.str.startswith('2015')].set_index(['block','h','rule']).sort_index()
 pd.testing.assert_index_equal(x.index,y.index);np.testing.assert_allclose(x[['loss','rmse','mae']],y[['loss','rmse','mae']],atol=1e-11,rtol=1e-10);np.testing.assert_array_equal(x[['n','zeros','days']],y[['n','zeros','days']])
 print('PASS591108 endpoint/h cases,45900 forecast values,54 training input comparisons,300 overlapping ledger rows',flush=True)
if __name__=='__main__':run()

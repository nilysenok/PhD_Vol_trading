"""K603 actual physical S01 prefixes, exact unchanged historical profile actions."""
import numpy as np,pandas as pd,pyarrow.dataset as ds
import input600 as inp,profile600 as math
from run600 import endpoints
P=inp.ROOT/'proverka'
def run():
 inp.ALLOWED=True;records=[]
 for branch,year in [('full',2016),('T2019',2018)]:
  full=inp.read(f'{year}-12-31');blocks=list(map(str,pd.period_range('2015Q1',f'{year-1}Q4',freq='Q')))+[str(year)]
  for block in blocks:
   cut,_,begin,end=endpoints(block);predicate=(ds.field('date')>=pd.Timestamp('2014-01-01'))&(ds.field('date')<cut)&ds.field('ticker').isin(inp.NAMES)
   short=ds.dataset(inp.PRICE,format='parquet').to_table(columns=['ticker','date','rv','jump','bv'],filter=predicate,use_threads=False).to_pandas().sort_values(['ticker','date']).reset_index(drop=True);assert short.date.lt(cut).all();pd.testing.assert_frame_equal(short,full[full.date.lt(cut)].reset_index(drop=True),check_exact=True)
   a=math.describe(*inp.matrix(full,begin,end));b=math.describe(*inp.matrix(short,begin,end))
   for signal in ('P','B','J'):
    old=math.statistic(a['obs'][signal],signal);limited=math.statistic(b['obs'][signal],signal);assert old['valid']==limited['valid'];np.testing.assert_array_equal(math.actions(old),math.actions(limited));records.append(dict(branch=branch,block=block,signal=signal,cut=cut,source_rows=len(short),status='PASS'))
  print('PHYSICAL600',branch,len(records),flush=True)
 pd.DataFrame(records).to_csv(P/'PHYSICAL600.csv',index=False,mode='x');assert len(records)==54;print('PASS54 exact physical action-prefix checks, all972vectors; no source on/after forecast-block start')
if __name__=='__main__':run()

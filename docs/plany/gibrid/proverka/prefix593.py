from io593 import store_csv
"""K596 actual Arrow prefix before endpoint queries, fixed forecasts, no labels."""
import numpy as np,pandas as pd,pyarrow.dataset as ds
import restore593 as restore,inputs593 as inp
P=inp.ROOT/'proverka'
def filtered(path,columns,axis,cut):
 assert pd.Timestamp('2014-01-01')<cut<=pd.Timestamp('2019-01-01')
 predicate=(ds.field(axis)>=inp.START)&(ds.field(axis)<cut)
 if axis=='date':predicate=predicate&ds.field('ticker').isin(inp.TICKERS)
 x=ds.dataset(path,format='parquet').to_table(columns=columns,filter=predicate,use_threads=False).to_pandas();assert x[axis].lt(cut).all();return x

def run():
 frozen=pd.read_csv(P/'freeze593.csv');params=pd.read_csv(P/'params593.csv',float_precision='round_trip');cases=[];all_history={}
 for branch,year in [('full',2016),('test',2018)]:
  all_history[branch]=restore.history(year);axis=pd.DatetimeIndex(sorted(set().union(*(set(x['dates']) for x in all_history[branch].values()))))
  for block,h in frozen[frozen.branch.eq(branch)][['block','h']].drop_duplicates().itertuples(index=False,name=None):
   start=pd.Period(block,freq='Q').start_time if 'Q' in block else pd.Timestamp(block+'-01-01');end=pd.Period(block,freq='Q').end_time.normalize() if 'Q' in block else pd.Timestamp(block+'-12-31');days=axis[(axis>=start)&(axis<=end)]
   for edge,s in [('first',days[0]),('last',days[-1])]:cases.append((branch,year,block,h,start,edge,s))
 records=[]
 for cut in sorted({v[-1] for v in cases}):
  price=filtered(inp.PRICE,['ticker','date','rv','jump','bv'],'date',cut).sort_values(['ticker','date']).reset_index(drop=True);short={}
  for ticker in inp.TICKERS:
   one=price[price.ticker.eq(ticker)].reset_index(drop=True);path=inp.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(ticker+'.parquet');bars=filtered(path,['timestamp','open','close'],'timestamp',cut).sort_values('timestamp').reset_index(drop=True);short[ticker]=inp.states(one,bars,ticker)
  for branch,year,block,h,start,edge,s in cases:
   if s!=cut:continue
   full=inp.query(all_history[branch],[s],h,False);limited=inp.query(short,[s],h,False)
   for field in ['B','active','supported','t','R','T','C','source_date']:np.testing.assert_array_equal(full[field],limited[field])
   model=restore.model(params,branch,start,h);a=restore.independent_issue(full,model);b=restore.independent_issue(limited,model)
   for rule in a:np.testing.assert_array_equal(a[rule],b[rule])
   records.append(dict(branch=branch,block=block,h=h,edge=edge,date=s,source_rows=len(price),supported=int(limited['supported'].sum()),names=17,status='PASS'))
  print('PREFIX593',cut.date(),len(records),flush=True)
 out=pd.DataFrame(records);assert len(out)==108;store_csv(out,P/'PREFIX593.csv',index=False);print('PASS108 endpoint vectors/1836 name cases, all9 forecasts exactly invariant; actual sources physically filtered before materialisation',flush=True)
if __name__=='__main__':run()

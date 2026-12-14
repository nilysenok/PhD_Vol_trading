"""Independent SECTOR_450 source inventory; no stock or forecast readers."""
from pathlib import Path
import hashlib
import json
import datetime as dt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[4]
DOC=ROOT/'docs/plany/gibrid'
ARCHIVE=ROOT.parent/'PhD_Vol_trading_gl3v_xgb/moex_discovery/data/dataset_final/02_external/candles_10m'
NAMES=('MOEXCH','MOEXCN','MOEXEU','MOEXFN','MOEXMM','MOEXOG','MOEXTL','IMOEX')
ENDS=('2016-12-31','2018-12-31','2019-12-31','2025-12-31','2026-02-03')

def daily(raw):
 b=raw.copy();b['begin']=pd.to_datetime(b.begin);b['end']=pd.to_datetime(b.end)
 assert not b.begin.duplicated().any()
 assert b.end.ge(b.begin).all() and np.isfinite(b.close).all() and b.close.gt(0).all()
 mask=b.begin.dt.time.ge(dt.time(10))&b.end.dt.time.lt(dt.time(18,30))&b.begin.dt.normalize().eq(b.end.dt.normalize())
 b=b.loc[mask].sort_values('begin');b['date']=b.begin.dt.normalize();out=[]
 for date,g in b.groupby('date',sort=True):
  if len(g)>=10:out.append((date,len(g),float(g.close.iloc[-1]),float(np.median(g.close.iloc[:5].to_numpy()))))
 return pd.DataFrame(out,columns=['date','n','r','e'])

def sha(days):
 raw=''.join(f'{r.date:%Y-%m-%d}|{int(r.n)}|{float(r.r).hex()}|{float(r.e).hex()}\n' for r in days.sort_values('date').itertuples())
 return hashlib.sha256(raw.encode()).hexdigest()

def inventory():
 rows=[]
 for last in ENDS:
  dates=[];stop=pd.Timestamp(last)+pd.Timedelta(days=1)
  for name in NAMES:
   # Both begin and end bounded before any observations are materialized.
   raw=pq.read_table(ARCHIVE/f'{name}.parquet',columns=['begin','end','close'],filters=[('begin','>=','2014-01-01'),('begin','<',stop.strftime('%Y-%m-%d')),('end','<',stop.strftime('%Y-%m-%d'))]).to_pandas()
   assert pd.to_datetime(raw.begin).ge('2014-01-01').all() and pd.to_datetime(raw.begin).lt(stop).all() and pd.to_datetime(raw.end).lt(stop).all()
   days=daily(raw);ix=pd.DatetimeIndex(days.date);dates.append(ix)
   rows.append(dict(end=last,series=name,raw_rows=len(raw),days=len(days),first='' if days.empty else f'{ix.min():%Y-%m-%d}',last='' if days.empty else f'{ix.max():%Y-%m-%d}',sha256=sha(days)))
  common=dates[0]
  for ix in dates[1:]:common=common.intersection(ix)
  rows.append(dict(end=last,series='ALL',raw_rows=np.nan,days=len(common),first='' if not len(common) else f'{common.min():%Y-%m-%d}',last='' if not len(common) else f'{common.max():%Y-%m-%d}',sha256=''))
 return pd.DataFrame(rows)

if __name__=='__main__':
 own=inventory().rename(columns={'series':'name','raw_rows':'bars'});own.to_csv(DOC/'proverka/sector_INDEPENDENT.csv',index=False)
 stored=pd.read_csv(DOC/'sector/INVENTORY.csv',keep_default_na=False)
 own['bars']=own.bars.map(lambda v:'' if pd.isna(v) else str(int(v)))
 for col in ('end','name','first','last','sha256'):own[col]=own[col].astype(str)
 left=own.set_index(['end','name']).sort_index();right=stored.set_index(['end','name']).sort_index()
 pd.testing.assert_index_equal(left.index,right.index)
 for col in ('days',):np.testing.assert_array_equal(left[col].to_numpy(dtype=int),right[col].to_numpy(dtype=int))
 for col in ('bars','first','last','sha256'):np.testing.assert_array_equal(left[col].astype(str),right[col].astype(str),err_msg=col)
 print(own.to_string(index=False),flush=True);print('PASS sector inventory: 45 rows, exact days/bars/bounds/SHA, no forecasts',flush=True)

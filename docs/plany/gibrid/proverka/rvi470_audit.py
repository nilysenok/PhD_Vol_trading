"""Independent RVI_470 exact-grid inventory. No forecasts, stocks or outcomes."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[4]
DOC=ROOT/'docs/plany/gibrid'
ARCHIVE=ROOT.parent/'PhD_Vol_trading_gl3v_xgb/moex_discovery/data/dataset_final/02_external/candles_10m/RVI.parquet'
ENDS=('2016-12-31','2018-12-31','2019-12-31','2025-12-31','2026-02-03')
GRID=pd.to_timedelta(np.arange(600,1101,10),unit='min')

def inspect(raw):
 b=raw.copy();b['begin']=pd.to_datetime(b.begin);b['end']=pd.to_datetime(b.end)
 assert not b.begin.duplicated().any(),'Duplicate begin'
 assert b.begin.dt.normalize().eq(b.end.dt.normalize()).all(),'Different begin/end dates'
 assert b.end.ge(b.begin).all(),'Negative duration'
 assert np.isfinite(b.close).all() and b.close.gt(0).all(),'Invalid close'
 b=b.sort_values('begin');b['date']=b.begin.dt.normalize();b['offset']=b.begin-b.date
 grid=b.loc[b.offset.isin(GRID)];valid=grid.loc[grid.end.lt(grid.begin+pd.Timedelta(minutes=10))]
 matrix=valid.pivot(index='date',columns='offset',values='close').reindex(columns=GRID).sort_index();matrix=matrix.loc[matrix.notna().all(axis=1)]
 assert matrix.shape[1]==51 and np.isfinite(matrix.to_numpy()).all()
 rawsha=''.join(f'{d:%Y-%m-%d}|'+'|'.join(float(v).hex() for v in values)+'\n' for d,values in zip(matrix.index,matrix.to_numpy()))
 return dict(raw_bars=len(b),grid_bars=len(grid),valid_end_bars=len(valid),full_days=len(matrix),first='' if matrix.empty else f'{matrix.index.min():%Y-%m-%d}',last='' if matrix.empty else f'{matrix.index.max():%Y-%m-%d}',unchanged_pairs=int((np.diff(matrix.to_numpy(),axis=1)==0).sum()),all_pairs=50*len(matrix),sha256=hashlib.sha256(rawsha.encode()).hexdigest())

def inventory():
 rows=[]
 for last in ENDS:
  stop=pd.Timestamp(last)+pd.Timedelta(days=1)
  raw=pq.read_table(ARCHIVE,columns=['begin','end','close'],filters=[('begin','>=','2014-01-01'),('begin','<',stop.strftime('%Y-%m-%d'))]).to_pandas()
  begins=pd.to_datetime(raw.begin);assert begins.ge('2014-01-01').all() and begins.lt(stop).all()
  rows.append(dict(end=last,**inspect(raw)))
 return pd.DataFrame(rows)

if __name__=='__main__':
 own=inventory();own.to_csv(DOC/'proverka/rvi470_INDEPENDENT.csv',index=False);print(own.to_string(index=False),flush=True)
 saved=pd.read_csv(DOC/'rvi470/INVENTORY.csv',keep_default_na=False)
 mapped=own.rename(columns=dict(raw_bars='raw',grid_bars='grid',valid_end_bars='usable',full_days='full',unchanged_pairs='same',all_pairs='pairs'))
 pd.testing.assert_frame_equal(mapped[saved.columns].reset_index(drop=True),saved.reset_index(drop=True),check_exact=True)
 print('PASS independent inventory: all5 rows/allcounts/bounds/5SHA exactly equal; no forecasts or extra diagnostics',flush=True)

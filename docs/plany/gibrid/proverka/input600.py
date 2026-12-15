"""Independent K603 isolated S01 reader; no forecasts or candle input."""
from pathlib import Path
import hashlib,csv
import numpy as np,pandas as pd,pyarrow.dataset as ds
REPO=Path(__file__).resolve().parents[4];ROOT=REPO/'docs/plany/gibrid'
PRICE=REPO.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
NAMES=tuple(sorted(('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')))
ALLOWED=False;INPUT=[]
def sha(x):return hashlib.sha256(pd.util.hash_pandas_object(x,index=False).to_numpy().tobytes()).hexdigest()
def read(end):
 assert ALLOWED and end in ('2016-12-31','2018-12-31')
 pred=(ds.field('date')>=pd.Timestamp('2014-01-01'))&(ds.field('date')<pd.Timestamp(end)+pd.Timedelta(days=1))&ds.field('ticker').isin(NAMES)
 out=ds.dataset(PRICE,format='parquet').to_table(columns=['ticker','date','rv','jump','bv'],filter=pred,use_threads=False).to_pandas().sort_values(['ticker','date']).reset_index(drop=True)
 assert out.date.between('2014-01-01',end).all() and set(out.ticker)==set(NAMES) and not out.duplicated(['ticker','date']).any()
 with (ROOT/'g006/parts/a558/sources.csv').open() as f:refs={x['ticker']:x['source_sha'] for x in csv.DictReader(f) if x['end']==end}
 for ticker in NAMES:
  own=out[out.ticker.eq(ticker)].reset_index(drop=True);digest=sha(own);assert digest==refs[ticker];INPUT.append(dict(end=end,ticker=ticker,n=len(own),sha256=digest))
 return out

def matrix(frame,start,end):
 p=frame[frame.date.between(pd.Timestamp(start),pd.Timestamp(end))]
 days=pd.DatetimeIndex(sorted(p.date.unique()));rv=p.pivot(index='date',columns='ticker',values='rv').reindex(index=days,columns=NAMES).to_numpy();jump=p.pivot(index='date',columns='ticker',values='jump').reindex(index=days,columns=NAMES).to_numpy()
 return days,rv,jump

"""Persist independent six-field S02 provenance; no forecasts or statistics."""
import krug551 as m
from krug551 import pd
ends=('2016-12-31','2018-12-31','2019-12-31','2025-12-31','2026-02-03')
reference=pd.read_csv(m.ROOT/'deep_530/sources.csv').set_index(['end','ticker'])
rows=[]
for end in ends:
 for name in m.TICKERS:
  path=m.raw_audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(name+'.parquet')
  t=m.raw_audit.read(path,m.FIELDS,end);t=t.astype({k:'float64' for k in m.FIELDS[1:]}).copy();t.timestamp=t.timestamp.astype('datetime64[ns]');t.insert(0,'ticker',name);t=t.sort_values('timestamp').reset_index(drop=True)
  sha=m.raw_audit.sha(t);known=reference.loc[(end,name)]
  assert sha==known.sha256 and len(t)==known.rows
  rows.append(dict(end=end,ticker=name,rows=len(t),sha256=sha))
 print('PASS',end,flush=True)
pd.DataFrame(rows).to_csv(m.ROOT/'proverka/FLOW_SOURCES_ALL_551.csv',index=False)
print('PASS85 full S02 input hashes for paired profiles; no forecast evaluation',flush=True)

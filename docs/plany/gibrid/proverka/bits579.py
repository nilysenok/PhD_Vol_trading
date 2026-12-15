"""Registered K582 binary signals: independent raw reconstruction and prefix hashes."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
import krug579 as m
R=m.ROOT;OUT=R/'proverka'
assert (OUT/'VERDIKT_EARLY_579.md').exists()
assert 'PASS independent579 all forecasts' in (OUT/'CHECK_579_INITIAL.txt').read_text()
m.FINAL_APPROVED=True
raw=m.read_raw('2026-02-03');q=m.append(m.STATES[id(raw)],raw[['ticker','date']].copy())
cols=['x5','x22','x63','t5','t22','t63']
ready=np.isfinite(q[cols]).all(1)
a=q[['ticker','date','feature_source',*cols]].rename(columns={'feature_source':'u'})
a.insert(3,'ready',ready)
assert (a.loc[a.u.notna(),'u']<a.loc[a.u.notna(),'date']).all()
assert a.date.le('2026-02-03').all() and not a.duplicated(['ticker','date']).any()
a.to_csv(OUT/'BITS_579.csv',index=False,float_format='%.17g',mode='x')
pd.DataFrame([dict(file='BITS_579.csv',sha256=hashlib.sha256((OUT/'BITS_579.csv').read_bytes()).hexdigest())]).to_csv(OUT/'FROZEN_BITS_579.csv',index=False,mode='x')
# Compare every prefix to its independently constructed original state SHA.
refs=pd.concat([pd.read_csv(OUT/'early_579/sources.csv'),pd.read_csv(OUT/'GRID_579.csv')]).drop_duplicates(['end','ticker'])
assert len(refs)==85
for r in refs.itertuples():
 tab=m.STATES[id(raw)][r.ticker];sub=tab.loc[tab.index<=pd.Timestamp(r.end)]
 digest=hashlib.sha256(pd.util.hash_pandas_object(sub.reset_index(names='date'),index=False).to_numpy().tobytes()).hexdigest()
 assert len(sub)==r.n and int(sub.x5.notna().sum())==r.available and digest==r.state_sha,(r.end,r.ticker)
print('PASS all85 independently frozen prefix state SHA; max date03.02.2026',flush=True)
b=pd.read_csv(R/'deep_579/BITS.csv',parse_dates=['date','u'],float_precision='round_trip')
keys=['ticker','date'];a=a.set_index(keys).sort_index();b=b.set_index(keys).sort_index();assert a.index.equals(b.index)
pd.testing.assert_series_equal(a.u,b.u,check_names=False,check_exact=True)
np.testing.assert_array_equal(a.ready.to_numpy(bool),b.ready.to_numpy(bool))
for col in cols:
 np.testing.assert_array_equal(np.isnan(a[col]),np.isnan(b[col]));np.testing.assert_array_equal(a[col],b[col]);assert b.loc[b.ready.astype(bool),col].isin([0.,1.]).all()
assert b.loc[~b.ready.astype(bool),cols].isna().all().all()
pd.DataFrame([dict(rows=len(a),ready=int(a.ready.sum()),missing=int((~a.ready).sum()),compared=len(a)*8,exact=True,prefix_checks=85)]).to_csv(OUT/'BITS_CHECK_579.csv',index=False,mode='x')
print('PASS BITS',len(a),'rows',len(a)*8,'values/date/ready comparisons exactly',int(a.ready.sum()),'ready',flush=True)

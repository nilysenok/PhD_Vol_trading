"""Independent frozen-prefix, cache-key, registry and manifest audit for R4."""
from pathlib import Path
import hashlib,json
import pandas as pd
from independent import r3,QCOL
from admission import inputs
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5];DOC=ROOT/'docs/plany/gibrid';R=DOC/'g006/reserve/r5';AUTHOR=R.parent
raw,calendar,source=inputs();query,facts=r3.join_quotes(raw);history=query.merge(facts[['ticker','date','tp','rv']],on=['ticker','date'],validate='one_to_one');prefix=pd.read_csv(R/'prefix.csv');assert len(prefix)==3
code=[AUTHOR/name for name in ['R5.md','personal_r5.py','report_r5.py','run_r5.py','bounds_r4.py','run_r3.py','cross_r3.py','report_r3.py','run_r2.py','switch_r2.py']];digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();version=[digest(p) for p in code+[HERE/'ADMISSION.json']];inputcsv=pd.read_csv(R/'input.csv')
for row in prefix.itertuples():
 tau=pd.Timestamp(row.tau);q=query.loc[query.date.dt.quarter.eq(row.quarter)].reset_index(drop=True);h=history.loc[history.date.lt(tau)&history.tp.lt(tau)].reset_index(drop=True);folder=ROOT/f'data/regen/gl3v_gibrid/g006/r5/{row.key}'
 a=pd.read_parquet(folder/'queries.parquet');assert list(a.columns)==QCOL;pd.testing.assert_frame_equal(a.sort_values(['ticker','date']).reset_index(drop=True),q.sort_values(['ticker','date']).reset_index(drop=True),check_exact=True)
 a=pd.read_parquet(folder/'history.parquet');assert (a.date.lt(tau)&a.tp.lt(tau)).all();pd.testing.assert_frame_equal(a[h.columns].sort_values(['ticker','date']).reset_index(drop=True),h.sort_values(['ticker','date']).reset_index(drop=True),check_exact=True)
 a=pd.read_parquet(folder/'facts.parquet');e=facts.loc[facts.date.dt.quarter.eq(row.quarter)].reset_index(drop=True);pd.testing.assert_frame_equal(a[e.columns].sort_values(['ticker','date']).reset_index(drop=True),e.sort_values(['ticker','date']).reset_index(drop=True),check_exact=True);assert row.known==len(h) and row.n==len(q) and pd.Timestamp(row.last_tp)==h.tp.max()
 spec=dict(h=22,period='val2018',quarter=row.quarter,tau=str(tau.date()),boundary='tp<tau,date<tau');key=hashlib.sha256(json.dumps([spec,version,inputcsv.sha256.tolist()],sort_keys=True).encode()).hexdigest();assert key==row.key
manifest=pd.read_csv(R/'manifest.csv');assert not manifest.file.duplicated().any()
for row in manifest.itertuples():assert digest(ROOT/row.file)==row.sha256
registry=pd.read_csv(R/'registry.csv');assert len(registry)==44 and registry.period.eq('val2018').all() and registry.h.eq(22).all();assert len(registry.loc[registry.kind.eq('new')])==40;assert set(registry.loc[registry.kind.eq('repeat'),'rule'])=={'B_M','D_M'};assert set(registry.loc[registry.kind.eq('diagnostic'),'rule'])=={'Xmean_M','Xmean_C'};tickers=json.loads((HERE/'ADMISSION.json').read_text())['tickers'];assert len(tickers)==17 and sorted(query.ticker.unique())==tickers
from independent import assignments
donors=assignments(tickers)
for ticker,values in donors.items():assert set(values)==set(tickers)-{ticker} and len(values)==16
for k in range(16):assert sorted(v[k] for v in donors.values())==tickers
assert len(inputcsv)==6
for r in source:assert inputcsv.loc[inputcsv.name.eq(Path(r['path']).name),'sha256'].iloc[0]==r['sha256']
assert (ROOT/'data/regen/gl3v_gibrid/g006/r5/h22.parquet').stat().st_mtime>(HERE/'ADMISSION.json').stat().st_mtime
print('PASS: 3 target-free frozen QUERY prefixes, exact mature HISTORY and separate FACTS; 3 independent cache keys; manifest',len(manifest),'hashes; registry 40 new+2 repeats+2 diagnostic val2018 only; 6 inputs')

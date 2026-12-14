"""R3 emitted frozen prefixes, source/output hashes and registered scope."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5];DOC=ROOT/'docs/plany/gibrid';R=DOC/'g006/reserve/r3';sys.path.insert(0,str(HERE))
from admission import inputs
from independent import join_quotes,QCOL
raw,calendar,source=inputs();query,facts=join_quotes(raw);history=query.merge(facts[['ticker','date','tp','rv']],on=['ticker','date'],validate='one_to_one');prefix=pd.read_csv(R/'prefix.csv');assert len(prefix)==3
for row in prefix.itertuples():
 tau=pd.Timestamp(row.tau);q=query.loc[query.date.dt.quarter.eq(row.quarter)].reset_index(drop=True);h=history.loc[history.date.lt(tau)&history.tp.lt(tau)].reset_index(drop=True);d=ROOT/f'data/regen/gl3v_gibrid/g006/r3/{row.key}'
 a=pd.read_parquet(d/'queries.parquet');assert list(a.columns)==QCOL;pd.testing.assert_frame_equal(a.sort_values(['ticker','date']).reset_index(drop=True),q.sort_values(['ticker','date']).reset_index(drop=True),check_exact=True)
 a=pd.read_parquet(d/'history.parquet');assert (a.date.lt(tau)&a.tp.lt(tau)).all();assert set(h.columns).issubset(a.columns);pd.testing.assert_frame_equal(a[h.columns].sort_values(['ticker','date']).reset_index(drop=True),h.sort_values(['ticker','date']).reset_index(drop=True),check_exact=True)
 a=pd.read_parquet(d/'facts.parquet');e=facts.loc[facts.date.dt.quarter.eq(row.quarter)].reset_index(drop=True);pd.testing.assert_frame_equal(a[e.columns].sort_values(['ticker','date']).reset_index(drop=True),e.sort_values(['ticker','date']).reset_index(drop=True),check_exact=True);assert row.known==len(h) and row.n==len(q) and pd.Timestamp(row.last_tp)==h.tp.max()
manifest=pd.read_csv(R/'manifest.csv');assert not manifest.file.duplicated().any()
for row in manifest.itertuples():assert hashlib.sha256((ROOT/row.file).read_bytes()).hexdigest()==row.sha256
registry=pd.read_csv(R/'registry.csv');assert len(registry)==13 and registry.period.eq('val2018').all() and registry.h.eq(22).all();assert set(registry.loc[registry.kind.eq('new'),'rule'])=={'P00','P01','P10','P11','W0','W1','m0','m1'};assert set(registry.loc[registry.kind.eq('repeat'),'rule'])=={'D0','F','G'};assert set(registry.loc[registry.kind.eq('diagnostic'),'rule'])=={'H0','H1'}
source_actual=pd.read_csv(R/'input.csv');assert len(source_actual)==6
for r in source:assert source_actual.loc[source_actual.name.eq(Path(r['path']).name),'sha256'].iloc[0]==r['sha256']
assert (ROOT/'data/regen/gl3v_gibrid/g006/r3/h22.parquet').stat().st_mtime>(HERE/'ADMISSION.json').stat().st_mtime
old=json.loads((HERE.parent/'r2/PROVENANCE_SHA.json').read_text());logpath=ROOT.parent/'PhD_Vol_trading_gl3v_harj/docs/plany/harj/POD/K11/T2019.csv';logs=pd.read_csv(logpath,comment='#',usecols=['id','h','adm','n_min','obuchenie_do','cel_do']);logs=logs.loc[logs.id.eq('K11.Jl15')];assert hashlib.sha256(logs.to_csv(index=False).encode()).hexdigest()==old[str(logpath)+'#training_metadata_K11.Jl15'];assert pd.to_datetime(logs.obuchenie_do).le('2017-12-31').all() and pd.to_datetime(logs.cel_do).le('2017-12-31').all()
print('PASS: 3 frozen target-free QUERY prefixes, 3 exact mature histories and separate facts; manifest',len(manifest),'hashes; registry 8 new +3 repeats +2 bounds val2018 only; 6 inputs')

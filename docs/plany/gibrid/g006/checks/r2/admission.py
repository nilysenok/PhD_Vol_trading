"""R2 offline-val2018 structural/provenance gate. Never imports source load()."""
from pathlib import Path
import ast,hashlib,json,re,subprocess
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5];DOC=ROOT/'docs/plany/gibrid';HARJ=ROOT.parent/'PhD_Vol_trading_gl3v_harj';SOURCE=HARJ/'docs/plany/harj/ITOG2/ryady';CARD=DOC/'g006/reserve/R2.md'
COLS=['ticker','date','tp','rv','f','step','rol'];FILTERS=[('rol','==','val2018'),('date','>=',pd.Timestamp('2018-01-01')),('date','<',pd.Timestamp('2019-01-01')),('tp','>=',pd.Timestamp('2018-01-01')),('tp','<',pd.Timestamp('2019-01-01'))];READ={}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 READ[str(p)]=h.hexdigest();return h.hexdigest()
def metadata_source_names():
 p=ROOT/'models_v2/gl3v/gibrid/krug36_core.py';tree=ast.parse(p.read_text());value=[ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='NAMES' for t in n.targets)];assert len(value)==1;sha(p);return value[0]
def gate():
 assert ROOT.name=='PhD_Vol_trading_gl3v_gibrid';assert subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()=='gl3-v-gibrid';commit=subprocess.check_output(['git','log','-1','--format=%H','--',str(CARD.relative_to(ROOT))],cwd=ROOT,text=True).strip();assert subprocess.check_output(['git','show',commit+':'+str(CARD.relative_to(ROOT))],cwd=ROOT)==CARD.read_bytes()
 sha(CARD);names=metadata_source_names();assert names==('K11.Jl15','K14.L6250.J5-6-8-10-12.W62.U125');manifest=pd.read_csv(DOC/'krug_36/MANIFEST.csv',usecols=['path','sha256','h','period']);manifest=manifest.loc[manifest.period.eq('T2019')];expected={Path(row.path).name:row.sha256 for row in manifest.itertuples()};assert len(expected)==6
 # Parse only filename/SHA matches from the existing package README; do not print metrics.
 readme=(SOURCE/'README.md').read_text();package=dict(re.findall(r'(HARJ_\S+\.parquet) — ([0-9a-f]{64})',readme));sha(SOURCE/'README.md')
 calendar_path=Path(pd.read_csv(DOC/'proverka/INPUTS509_AUDIT.csv',usecols=['path']).path.iloc[0]);cal=pd.read_parquet(calendar_path,columns=['ticker','date'],filters=[('date','>=',pd.Timestamp('2018-01-01')),('date','<',pd.Timestamp('2019-01-01'))]);assert cal.ticker.nunique()==17 and not cal.duplicated(['ticker','date']).any();calendar={t:g.sort_values('date').date.to_numpy() for t,g in cal.groupby('ticker')};READ[str(calendar_path)+'#2018[ticker,date]']=hashlib.sha256(pd.util.hash_pandas_object(cal.sort_values(['ticker','date']).reset_index(drop=True),index=False).to_numpy().tobytes()).hexdigest()
 # Metadata from K11 test-log only, no m17/test fields are materialized.
 logpath=HARJ/'docs/plany/harj/POD/K11/T2019.csv';logs=pd.read_csv(logpath,comment='#',usecols=['id','h','adm','n_min','obuchenie_do','cel_do']);logs=logs.loc[logs.id.eq('K11.Jl15')];assert set(logs.h)=={1,5,22} and logs.adm.all();assert pd.to_datetime(logs.obuchenie_do).le('2017-12-31').all() and pd.to_datetime(logs.cel_do).le('2017-12-31').all();READ[str(logpath)+'#training_metadata_K11.Jl15']=hashlib.sha256(logs.to_csv(index=False).encode()).hexdigest()
 codefiles=['models_v2/gl3v/harj_pod/pd_dvizhok.py','models_v2/gl3v/harj_pod/pd_spec.py','models_v2/gl3v/harj_centr/ct_dvizhok.py','models_v2/gl3v/harj_centr/ct_spec.py','models_v2/gl3v/harj_k3/k3_dvizhok.py','models_v2/gl3v/harj_k2/defect.py','models_v2/gl3v/t1/feat.py']
 for name in codefiles:sha(HARJ/name)
 # Source was independently reviewed: both run_test use immutable2014–17 masks,
 # explicit tp<=TRAIN_END, split_check, fit_ticker's training-onlyOLS and filter.
 observations=[]
 for h,total in [(1,4301),(5,4233),(22,3944)]:
  frames=[]
  for name in names:
   filename=f'HARJ_{name}_T2019_h{h}.parquet';path=SOURCE/filename;digest=sha(path);assert expected[filename]==digest and package[filename]==digest
   p=pd.read_parquet(path,columns=COLS,filters=FILTERS).sort_values(['ticker','date']).reset_index(drop=True);assert p.rol.eq('val2018').all() and p.step.eq(2019).all() and p.ticker.nunique()==17 and not p.duplicated(['ticker','date']).any();assert p.date.between('2018-01-01','2018-12-31').all() and p.tp.between('2018-01-01','2018-12-31').all();assert np.isfinite(p[['rv','f']]).all().all() and p.f.gt(0).all()
   # Same established M17 zero-RV mask as36; do not remove dates from calendar.
   zeros=int(p.rv.le(0).sum());valid=p.loc[p.rv.gt(0)].reset_index(drop=True);assert len(valid)==total
   for ticker,g in p.groupby('ticker'):
    days=calendar[ticker];pos=np.searchsorted(days,g.date.to_numpy());assert (pos+h<len(days)).all();np.testing.assert_array_equal(days[pos],g.date.to_numpy());np.testing.assert_array_equal(days[pos+h],g.tp.to_numpy())
   observations.append(dict(h=h,name=name,sha256=digest,rows=len(p),valid=len(valid),zero_RV=zeros,first=str(p.date.min()),last=str(p.date.max()),max_tp=str(p.tp.max()),step=2019,role='val2018'));frames.append(valid)
  pd.testing.assert_frame_equal(frames[0][['ticker','date','tp','rv','step','rol']],frames[1][['ticker','date','tp','rv','step','rol']],check_exact=True)
 pd.DataFrame(observations).to_csv(HERE/'PROVENANCE_INPUT.csv',index=False);logs.to_csv(HERE/'TRAIN_METADATA_K11.csv',index=False);(HERE/'PROVENANCE_SHA.json').write_text(json.dumps(READ,indent=2,sort_keys=True)+'\n')
 result=dict(status='STRUCTURAL_PASS_PENDING_MUTUAL_CONFIRMATION',card_sha256=READ[str(CARD)],card_commit=commit,fit_target_bound='2017-12-31',fit_bound_basis='K11 training metadata plus both run_test/split_check source proofs; K14 uses same literal target guard',architecture_selection_posthoc=True,scope='offline val2018 T2019 branch only',roles=['val2018'],origin_start='2018-01-01',origin_end_exclusive='2019-01-01',target_start='2018-01-01',target_end_exclusive='2019-01-01',allowed_projection=COLS,expected_valid_rows={'1':4301,'5':4233,'22':3944},historical_public_archive_claim=False,test2019_observation_reads=0,full_observation_reads=0,performance_calculations=0)
 (HERE/'STRUCTURAL_CHECK.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':gate()

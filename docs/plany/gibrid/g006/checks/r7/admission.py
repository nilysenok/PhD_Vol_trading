"""Independent R7-only input gate. No full/test loaders or performance metrics."""
from pathlib import Path
import hashlib,json,subprocess
import numpy as np
import pandas as pd
from independent import r3
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5];DOC=ROOT/'docs/plany/gibrid';R3=HERE.parent/'r3'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def inputs():
 source=ROOT.parent/'PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady';raw={};manifest=[];filters=[('rol','==','val2018'),('date','>=',pd.Timestamp('2018-01-01')),('date','<',pd.Timestamp('2019-01-01')),('tp','>=',pd.Timestamp('2018-01-01')),('tp','<',pd.Timestamp('2019-01-01'))]
 for h in (1,5,22):
  pair=[]
  for name in ('K14.L6250.J5-6-8-10-12.W62.U125','K11.Jl15'):
   p=source/f'HARJ_{name}_T2019_h{h}.parquet';f=pd.read_parquet(p,columns=['ticker','date','tp','rv','f','step','rol'],filters=filters).sort_values(['ticker','date']).reset_index(drop=True);assert f.step.eq(2019).all() and f.rol.eq('val2018').all() and f.ticker.nunique()==17;pair.append(f);manifest.append(dict(path=str(p),sha256=sha(p),h=h,model=name,n=len(f)))
  raw[h]=tuple(pair)
 calpath=ROOT.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet';cal=pd.read_parquet(calpath,columns=['ticker','date','rv'],filters=[('date','>=',pd.Timestamp('2018-01-01')),('date','<',pd.Timestamp('2019-01-01'))]).sort_values(['ticker','date']).reset_index(drop=True);return raw,cal,manifest

def gate():
 assert ROOT.name=='PhD_Vol_trading_gl3v_gibrid';assert subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()=='gl3-v-gibrid';card=DOC/'g006/reserve/R7.md';assert subprocess.check_output(['git','show','4da49f22a:'+str(card.relative_to(ROOT))],cwd=ROOT)==card.read_bytes()
 old=json.loads((R3/'PROVENANCE_SHA.json').read_text());checked={}
 for path,digest in old.items():
  if '/models_v2/' in path or path.endswith('.parquet'):
   assert sha(path)==digest,path;checked[path]=digest
 raw,cal,manifest=inputs();r3.check_calendar(raw,cal);previous=pd.read_csv(R3/'INPUT_MANIFEST.csv');known=pd.read_csv(DOC/'krug_36/MANIFEST.csv',usecols=['path','sha256','period']);known=known.loc[known.period.eq('T2019')];ref={Path(row.path).name:row.sha256 for row in known.itertuples()}
 fourth=pd.read_csv(HERE.parent/'r4/INPUT_MANIFEST.csv');fifth=pd.read_csv(HERE.parent/'r5/INPUT_MANIFEST.csv');sixth=pd.read_csv(HERE.parent/'r6/INPUT_MANIFEST.csv')
 for row in manifest:assert sixth.loc[sixth.path.eq(row['path']),'sha256'].iloc[0]==row['sha256']
 for row in manifest:assert fifth.loc[fifth.path.eq(row['path']),'sha256'].iloc[0]==row['sha256']
 for row in manifest:assert fourth.loc[fourth.path.eq(row['path']),'sha256'].iloc[0]==row['sha256']
 for row in manifest:assert previous.loc[previous.path.eq(row['path']),'sha256'].iloc[0]==row['sha256']==ref[Path(row['path']).name]
 for h,n in [(1,4301),(5,4233),(22,3944)]:assert raw[h][0].rv.gt(0).sum()==n
 tickers=sorted(raw[1][0].ticker.unique());assert len(tickers)==17 and set(cal.ticker)==set(tickers)
 for h in (1,5,22):assert set(raw[h][0].ticker)==set(tickers)
 pd.DataFrame({'ticker':tickers}).to_csv(HERE/'SOURCE_TICKERS.csv',index=False)
 query,facts=r3.join_quotes(raw);counts=query.loc[query.date.dt.quarter.ge(2)].groupby(query.loc[query.date.dt.quarter.ge(2)].date.dt.quarter).size().to_dict();assert counts=={2:1088,3:1105,4:731}
 logpath=ROOT.parent/'PhD_Vol_trading_gl3v_harj/docs/plany/harj/POD/K11/T2019.csv';logs=pd.read_csv(logpath,comment='#',usecols=['id','h','adm','n_min','obuchenie_do','cel_do']);logs=logs.loc[logs.id.eq('K11.Jl15')];old2=json.loads((HERE.parent/'r2/PROVENANCE_SHA.json').read_text());assert hashlib.sha256(logs.to_csv(index=False).encode()).hexdigest()==old2[str(logpath)+'#training_metadata_K11.Jl15'];assert logs.adm.all() and pd.to_datetime(logs.obuchenie_do).le('2017-12-31').all() and pd.to_datetime(logs.cel_do).le('2017-12-31').all()
 calsha=hashlib.sha256(pd.util.hash_pandas_object(cal,index=False).to_numpy().tobytes()).hexdigest();assert calsha==old['calendar_2018_ticker_date_rv'];checked['calendar_2018_ticker_date_rv']=calsha
 pd.DataFrame(manifest).to_csv(HERE/'INPUT_MANIFEST.csv',index=False);(HERE/'PROVENANCE_SHA.json').write_text(json.dumps(checked,indent=2,sort_keys=True)+'\n');mutual=json.loads((HERE/'MUTUAL_CONFIRMATION.json').read_text());assert mutual['status']=='PASS' and mutual['queries']==69
 synthetic=(HERE/'SYNTHETIC_FINAL_ALL.txt').read_text();assert '14 passed' in synthetic and 'failed' not in synthetic
 result=dict(status='PASS_VAL2018_OFFLINE',tickers=tickers,card_sha256=sha(card),card_commit='4da49f22a',scope='R7 only; h22 val2018 Q2-Q4; no full/test2019',source_files=6,fit_target_bound='2017-12-31',fit_basis='unchanged source code, K11 training journal, mandatory K14 target guard independently reviewed in checks/r2',calendar_preserves_zero_rv=True,short_quotes_before_short_rv_mask=True,quarter_counts=counts,query_contains_targets=False,query_allowed_columns=['ticker','date','F','G'],synthetic_tests=14,mutual_fixture_queries=69,architecture_selection_posthoc=True,performance_calculations=0,full_test_row_reads=0)
 (HERE/'ADMISSION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':gate()

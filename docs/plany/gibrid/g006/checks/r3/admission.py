"""Independent R3-only provenance and calendar gate, no performance computation."""
from pathlib import Path
import hashlib,json,subprocess,sys
import pandas as pd
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5];DOC=ROOT/'docs/plany/gibrid';R2=HERE.parent/'r2'
sys.path.insert(0,str(HERE));from independent import check_calendar,join_quotes

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def inputs():
 source=ROOT.parent/'PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady';raw={};manifest=[]
 filters=[('rol','==','val2018'),('date','>=',pd.Timestamp('2018-01-01')),('date','<',pd.Timestamp('2019-01-01')),('tp','>=',pd.Timestamp('2018-01-01')),('tp','<',pd.Timestamp('2019-01-01'))]
 for h in (1,5,22):
  frames=[]
  for name in ('K14.L6250.J5-6-8-10-12.W62.U125','K11.Jl15'):
   p=source/f'HARJ_{name}_T2019_h{h}.parquet';f=pd.read_parquet(p,columns=['ticker','date','tp','rv','f','step','rol'],filters=filters).sort_values(['ticker','date']).reset_index(drop=True);assert f.step.eq(2019).all() and f.rol.eq('val2018').all();assert f.ticker.nunique()==17
   frames.append(f);manifest.append(dict(path=str(p),sha256=sha(p),h=h,model=name,n=len(f)))
  raw[h]=tuple(frames)
 calpath=ROOT.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet';cal=pd.read_parquet(calpath,columns=['ticker','date','rv'],filters=[('date','>=',pd.Timestamp('2018-01-01')),('date','<',pd.Timestamp('2019-01-01'))]).sort_values(['ticker','date']).reset_index(drop=True)
 return raw,cal,manifest

def gate():
 assert ROOT.name=='PhD_Vol_trading_gl3v_gibrid';assert subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()=='gl3-v-gibrid'
 card=DOC/'g006/reserve/R3.md';assert subprocess.check_output(['git','show','c41470c8d:'+str(card.relative_to(ROOT))],cwd=ROOT)==card.read_bytes()
 old=json.loads((R2/'PROVENANCE_SHA.json').read_text());checked={}
 for path,digest in old.items():
  if '#' not in path and ('/models_v2/' in path or path.endswith('_T2019_h1.parquet') or path.endswith('_T2019_h5.parquet') or path.endswith('_T2019_h22.parquet')):
   assert sha(path)==digest,path;checked[path]=digest
 raw,cal,manifest=inputs();check_calendar(raw,cal)
 for h,n in [(1,4301),(5,4233),(22,3944)]:assert raw[h][0].rv.gt(0).sum()==n
 query,facts=join_quotes(raw);assert len(query)==3944
 evalq=query.date.dt.quarter.ge(2);counts=query.loc[evalq].groupby(query.loc[evalq].date.dt.quarter).size().to_dict();assert counts=={2:1088,3:1105,4:731}
 assert query.columns.to_list()==['ticker','date','F','G','f1','g1','f5','g5'];assert len(query)==len(facts)
 pd.DataFrame(manifest).to_csv(HERE/'INPUT_MANIFEST.csv',index=False)
 calsha=hashlib.sha256(pd.util.hash_pandas_object(cal,index=False).to_numpy().tobytes()).hexdigest();checked['calendar_2018_ticker_date_rv']=calsha
 (HERE/'PROVENANCE_SHA.json').write_text(json.dumps(checked,indent=2,sort_keys=True)+'\n')
 result=dict(status='PASS_VAL2018_OFFLINE',card_sha256=sha(card),card_commit='c41470c8d',scope='R3 only; offline h22 Q2-Q4 val2018; no full/test2019',source_files=6,allowed_columns=['ticker','date','tp','rv','f','step','rol'],fit_target_bound='2017-12-31',fit_basis='unchanged sources and independently reviewed training metadata/code in checks/r2',calendar_preserves_zero_rv=True,short_forecasts_joined_before_short_rv_filter=True,quarter_counts=counts,query_contains_targets=False,synthetic_tests=11,mutual_fixture_queries=69,mutual_exact_matches=True,architecture_selection_posthoc=True,performance_calculations=0,full_test_row_reads=0)
 (HERE/'ADMISSION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':gate()

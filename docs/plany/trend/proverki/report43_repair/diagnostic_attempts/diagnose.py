"""Read-only render diagnosis; no market/gate/model calls."""
import sys,os,hashlib,json,difflib,ast,copy
from pathlib import Path
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend');OUT=Path('/tmp/trend43_render_diag').resolve();CEL=ROOT/'docs/plany/trend/cel'
os.environ['NUMBA_CACHE_DIR']=str(OUT/'numba_cache');os.environ['MPLCONFIGDIR']=str(OUT/'mplcache')
sys.dont_write_bytecode=True;sys.path.insert(0,str(ROOT/'scripts/trend'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
frozen={str(p):sha(p) for p in (ROOT/'scripts/trend').glob('*.py')}
for p in (CEL/'reestr.csv',CEL/'selection43.csv',CEL/'vol_krug43.json',CEL/'control43.json',CEL/'vorota.csv',CEL.parent/'CEL_KRUG43.md'):frozen[str(p)]=sha(p)
def guard(event,args):
 if event=='open':
  p,mode,flags=args
  if isinstance(p,int):return
  if (mode and any(c in mode for c in 'wax+')) or (flags and flags&(1|2|64|512|1024)):
   if not Path(p).resolve().is_relative_to(OUT):raise PermissionError('diagnosis write outside TMP')
sys.addaudithook(guard)
import pandas as pd
real=pd.read_parquet;reads=[]
def bounded(path,*args,**kw):
 p=Path(path).resolve()
 if p.name!='daily.parquet' or not p.is_relative_to(CEL) or 'vorota' in p.parts:raise PermissionError('Only saved development series allowed')
 kw['filters']=[('date','<',pd.Timestamp('2021-12-31'))];reads.append({'path':str(p),'columns':kw.get('columns'),'filters':str(kw['filters'])});return real(path,*args,**kw)
pd.read_parquet=bounded
import cel_doc43 as DOC
import cel_run as R
import cel_dannye as D
import cel_dannye3 as D3
def forbidden(*a,**k):raise PermissionError('Market/model/gate forbidden for render diagnosis')
D.gate=forbidden;D.load_market=forbidden;D3.load_market3=forbidden;D3.read_hourly=forbidden;D.read_rate=forbidden;D.read_imoex=forbidden
actual=DOC.DOC43.read_text();df=R.read_reestr_all();expected=DOC.build(df)
(OUT/'expected.md').write_text(expected)
diff=''.join(difflib.unified_diff(actual.splitlines(True),expected.splitlines(True),fromfile='ROOT_saved',tofile='expected_from_saved_inputs'));(OUT/'render.diff').write_text(diff)
changes=[l for l in diff.splitlines() if l.startswith(('+','-')) and not l.startswith(('+++','---'))]
only=bool(changes) and all(l[1:].startswith('Reference43 provenance: ') for l in changes)
semantic=[]
for i in range(0,len(changes),2):
 a,b=changes[i:i+2]
 semantic.append(ast.literal_eval(a.split(': ',1)[1])==ast.literal_eval(b.split(': ',1)[1]))
stats=json.loads((CEL/'vol_krug43.json').read_text());reordered=copy.deepcopy(stats)
order=('version','tickers','dividend','convention','benchmark_rate','benchmark_formula','cash_policy')
for st in reordered.values():
 p=st['reference43_provenance']
 if p:st['reference43_provenance']={k:p[k] for k in order}
restored=DOC.build(df,stats=reordered)
assert all(sha(p)==h for p,h in frozen.items())
report={'saved_sha256':hashlib.sha256(actual.encode()).hexdigest(),'expected_sha256':hashlib.sha256(expected.encode()).hexdigest(),'changed_lines':len(changes),'only_provenance_dict_order_text':only,'all_provenance_values_equal':all(semantic),'reconstruct_original_insertion_order_restores_entire_saved_doc':restored==actual,'reads':reads,'frozen_before_after_exact':True,'models_executed':0,'raw_market_reads':0,'gate_reads':0}
(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

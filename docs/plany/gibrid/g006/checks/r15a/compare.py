"""Independent R15A table comparison; author reads gated by own full manifest."""
from pathlib import Path
import hashlib
import numpy as np,pandas as pd
from kernel import MODELS,RULES,REQUIRE
HERE=Path(__file__).resolve().parent;OWN=HERE/'own3';AUTHOR=HERE.parents[1]/'reserve/r15a/out'
def read(p):return pd.read_csv(p,float_precision='round_trip',dtype={'block':str})
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def own_part(part):return pd.concat([read(p) for p in sorted(OWN.glob(f'E*_{part}.csv.gz'))],ignore_index=True)
def keyed(q,key):
 assert not q.duplicated(key).any(),key
 return q.sort_values(key).set_index(key)
def compare(left,right,key,columns,strict=False):
 a,b=keyed(left,key),keyed(right,key);assert a.index.equals(b.index),('key mismatch',columns)
 out=[]
 for col in columns:
  x,y=a[col],b[col];assert x.isna().equals(y.isna()),('NA',col);ok=~x.isna();x,y=x[ok],y[ok]
  if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
   error=abs(x.to_numpy()-y.to_numpy());limit=np.zeros(len(error)) if strict else 1e-12+1e-12*abs(y.to_numpy());bad=error>limit
   out.append(dict(field=col,n=len(x),maxdiff=float(error.max()) if len(error) else 0.,mismatch=int(bad.sum())))
   if np.any(bad):raise AssertionError((col,a.loc[x.index[bad]].head().to_dict(),b.loc[y.index[bad]].head().to_dict()))
  else:assert x.astype(str).equals(y.astype(str)),('text',col)
 return out

def main():
 assert (OWN/'manifest.csv.gz').is_file(),'do not open author tables before own full freeze'
 pd.DataFrame([dict(file=p.name,sha256=sha(p)) for p in sorted(AUTHOR.glob('*.csv.gz'))]).to_csv(HERE/'AUTHOR_SHA_BEFORE.csv.gz',index=False,compression='gzip')
 result=[];keys=['branch','block','h','ticker','date']
 for part,cols,strict in [('forecasts',RULES,True),('mu',MODELS,True),('codes',MODELS+[f'active{r}' for r in MODELS]+['diffLW','diffAR','diffRW','diffAL','diffAW','diffAH'],True)]:
  a,b=own_part(part),read(AUTHOR/f'{part}.csv.gz');result += [dict(table=part,**r) for r in compare(a,b,keys,cols,strict)];print('PASS',part,len(a),flush=True)
  if part in ('forecasts','mu'):
   x=keyed(a,keys)[cols].to_numpy(dtype=np.float64);y=keyed(b,keys)[cols].to_numpy(dtype=np.float64);assert np.array_equal(x.view(np.uint64),y.view(np.uint64));print('BITWISE',part,x.size,flush=True)
 for part,keys in [('params',['branch','block','h','ticker','rule']),('matrix',['branch','block','h','ticker','rule','j','k']),('support',['branch','block','h','ticker','rule']),('weights',['branch','block','h','ticker','date','tp','g'])]:
  a,b=own_part(part),read(AUTHOR/f'{part}.csv.gz');cols=[c for c in a if c in b and c not in keys];result += [dict(table=part,**r) for r in compare(a,b,keys,cols)];print('PASS',part,len(a),flush=True)
 a,b=read(OWN/'R15A_EARLY_LEDGER.csv.gz'),read(AUTHOR/'R15A_EARLY_LEDGER.csv.gz');assert len(a)==len(b)==858 and a.attempts.sum()==b.attempts.sum()==234
 assert b.full_openings.eq(0).all() and b.test2019_openings.eq(0).all()
 # Representation conventions previously established in R14, applied explicitly only at comparison.
 a.loc[a.kind.eq('loss')&a.rule.isin(['E5','E22','E63']),'mse_mu']=np.nan
 a.loc[a.kind.eq('name'),'wins']=np.nan;a.loc[a.kind.eq('loss'),'status']='observed';a.loc[a.kind.eq('name')&a.status.eq('ok'),'status']='eligible';a.loc[a.kind.eq('contrast')&a.rule.str.startswith('C'),'status']='diagnostic'
 a=a.rename(columns={'without_date':'largest_tp','without_gain':'without_largest'})
 keys=['branch','block','h','kind','rule','ticker'];cols=[c for c in a if c in b and c not in keys and c not in ('gain','harm')]
 result += [dict(table='ledger',**r) for r in compare(a,b,keys,cols)];result += [dict(table='ledger_gain_harm',**r) for r in compare(a[a.kind=='contrast'],b[b.kind=='contrast'],keys,['gain','harm'])]
 print('PASS858ledger/234attempts',flush=True)
 pd.DataFrame(result).to_csv(HERE/'COMPARISON_INITIAL.csv.gz',index=False,compression='gzip')
 print('PASS primary R15A comparison')
if __name__=='__main__':main()

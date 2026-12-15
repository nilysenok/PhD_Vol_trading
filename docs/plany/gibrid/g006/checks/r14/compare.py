"""Compare only after independent early results are fully frozen."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from kernel import MODELS,RULES
HERE=Path(__file__).resolve().parent;OWN=HERE/'own0';AUTHOR=HERE.parents[1]/'reserve/r14/out'
# checks/r14 -> g006 is parents[1].
def read(p):return pd.read_csv(p,float_precision='round_trip',keep_default_na=True,dtype={'block':str})
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def own_part(part):return pd.concat([read(p) for p in sorted(OWN.glob(f'E*_{part}.csv.gz'))],ignore_index=True)
def keyed(q,key):
 assert not q.duplicated(key).any(),key
 return q.sort_values(key).set_index(key)
def compare(left,right,key,columns,strict=False):
 left=keyed(left,key);right=keyed(right,key);assert left.index.equals(right.index),(columns,'keys')
 out=[]
 for col in columns:
  x,y=left[col],right[col];assert x.isna().equals(y.isna()),('NA',col)
  ok=~x.isna();x=x[ok];y=y[ok]
  if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
   diff=np.abs(x.to_numpy()-y.to_numpy());limit=np.zeros(len(diff)) if strict else 1e-12+1e-12*np.abs(x.to_numpy());bad=diff>limit
   out.append(dict(field=col,n=len(x),maxdiff=float(diff.max()) if len(diff) else 0.,mismatch=int(bad.sum())))
   if np.any(bad):raise AssertionError((col,left.loc[x.index[bad]].head().to_dict(),right.loc[y.index[bad]].head().to_dict()))
  else:
   assert x.astype(str).equals(y.astype(str)),('text',col);out.append(dict(field=col,n=len(x),maxdiff=0,mismatch=0))
 return out

def main():
 assert (OWN/'manifest.csv.gz').is_file(),'do not open author results before independent freeze'
 author_files=sorted(AUTHOR.glob('*.csv.gz'));pd.DataFrame([dict(file=p.name,sha256=sha(p)) for p in author_files]).to_csv(HERE/'AUTHOR_SHA_BEFORE.csv.gz',index=False,compression='gzip')
 result=[];key=['branch','block','h','ticker','date']
 for part,cols,strict in [('forecasts',RULES,True),('mu',MODELS,True),('codes',MODELS+['active','g','z1','z2','z3','t1','t2','t3'],True)]:
  a=own_part(part);b=read(AUTHOR/f'{part}.csv.gz')
  if part=='codes':
   # States on IRAO windows crossing the registered break are outside definition.
   x=keyed(a,key);y=keyed(b,key);masked=x.E63_back.fillna('').str.contains('break')
   assert y.g.isna().equals(masked) and y.loc[masked,'active'].eq(0).all()
   x.loc[masked,['g','z1','z2','z3','t1','t2','t3']]=np.nan
   a=x.reset_index();print('NA representation aligned on registered inactive break rows',int(masked.sum()),flush=True)
  res=compare(a,b,key,cols,strict);result += [dict(table=part,**r) for r in res];print('PASS',part,len(a),flush=True)
 a=own_part('params');b=read(AUTHOR/'params.csv.gz');columns=[c for c in a if c not in ['branch','block','h','ticker','rule'] and c in b]
 result += [dict(table='params',**r) for r in compare(a,b,['branch','block','h','ticker','rule'],columns)];print('PASS params',len(a),flush=True)
 a=read(OWN/'R14_EARLY_LEDGER.csv.gz');b=read(AUTHOR/'R14_EARLY_LEDGER.csv.gz');key=['branch','block','h','kind','rule','ticker']
 assert len(a)==len(b)==1386 and a.attempts.sum()==b.attempts.sum()==450
 assert b.full_openings.eq(0).all() and b.test2019_openings.eq(0).all()
 # Export conventions: E actions have no fitted mu; individual wins are not a count criterion.
 a.loc[a.kind.eq('loss')&a.rule.isin(['E5','E22','E63']),'mse_mu']=np.nan
 a.loc[a.kind.eq('name'),'wins']=np.nan
 a.loc[a.kind.eq('loss'),'status']='observed'
 a.loc[a.kind.eq('name')&a.status.eq('ok'),'status']='eligible'
 a.loc[a.kind.eq('contrast')&a.rule.str.startswith('L'),'status']='diagnostic'
 a=a.rename(columns={'without_date':'largest_tp','without_gain':'without_largest'})
 numeric_contrast=[c for c in ('gain','harm') if c in a and c in b]
 result += [dict(table='ledger_gain_harm',**r) for r in compare(a.loc[a.kind.eq('contrast')],b.loc[b.kind.eq('contrast')],key,numeric_contrast)]
 common=[c for c in a if c in b and c not in key and c not in ('gain','harm')]
 result += [dict(table='ledger',**r) for r in compare(a,b,key,common)];print('PASS ledger1386, attempts450, zero full/test openings',flush=True)
 pd.DataFrame(result).to_csv(HERE/'COMPARISON_INITIAL.csv.gz',index=False,compression='gzip')
 print('OWN decision',read(OWN/'decision.csv.gz').to_dict('records'))
 print('PASS primary comparison')
if __name__=='__main__':main()

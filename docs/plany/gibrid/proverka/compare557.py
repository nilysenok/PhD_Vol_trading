"""Independent K560 EARLY comparisons; no final-period access."""
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'proverka/early_557';SRC=ROOT/'early_557'

def audit(name,keys,integers=()):
 a,b=[pd.read_csv(d/f'{name}.csv',float_precision='round_trip').set_index(keys,verify_integrity=True).sort_index() for d in (OUT,SRC)]
 if name=='validation':
  ref=pd.read_csv(SRC/'unbounded.csv',float_precision='round_trip').set_index(keys,verify_integrity=True).sort_index();pd.testing.assert_index_equal(ref.index,a.index);b['unbounded']=ref.loss
 pd.testing.assert_index_equal(a.index,b.index);assert set(a.columns)==set(b.columns)
 for col in a.columns:
  if col=='pg':assert a.pg.le(1e-9).all() and b.pg.le(1e-9).all();continue
  if col in integers:np.testing.assert_array_equal(a[col],b[col],err_msg=col)
  else:np.testing.assert_allclose(a[col],b[col],rtol=1e-12,atol=1e-14,equal_nan=True,err_msg=col)
 print('PASS',name,len(a),'max',abs(a.drop(columns=['pg'],errors='ignore')-b.drop(columns=['pg'],errors='ignore')).max().max())
 return a

v=audit('validation',['branch','block','h','k'],('n','names','zeros'));assert len(v)==162
old=pd.read_csv(ROOT/'proverka/early_555/validation.csv',float_precision='round_trip').set_index(['branch','block','h','k']).sort_index()
pd.testing.assert_index_equal(v.index,old.index);np.testing.assert_allclose(v.control,old.control,rtol=1e-12,atol=1e-14);print('PASS162 D controls retained against previous independent555')
q=audit('diagnostics',['branch','h','ticker','k'],('n','available','changed'));assert len(q)==306
assert len(audit('decomposition',['branch','h','rule']))==30
assert len(audit('calendar',['branch','h','ticker'],('n','hits','qx','px','false')))==102
assert len(audit('mechanism',['branch','h','month']))==72
ours=pd.read_csv(OUT/'coef.csv',float_precision='round_trip').drop_duplicates().set_index(['cut','h','ticker','model'],verify_integrity=True).sort_index();primary=pd.read_csv(SRC/'COEF.csv',float_precision='round_trip').set_index(ours.index.names,verify_integrity=True).sort_index()
pd.testing.assert_index_equal(ours.index,primary.index);np.testing.assert_array_equal(ours.n,primary.n);np.testing.assert_array_equal(ours.isna().sort_index(axis=1),primary.isna().sort_index(axis=1))
for z in (ours,primary):assert z[z.n.ge(22)].pg.le(1e-9).all() and z.filter(regex='^b').abs().fillna(0.).le(1).all().all()
print('PASS COEF structural masks',len(ours),'active',int(ours.n.ge(22).sum()),'max_beta_gap',abs(ours-primary).filter(regex='^b').max().max())
print('PASS independent early K560 comparisons only; no final results opened')

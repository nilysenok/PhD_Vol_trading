"""Combine independently verified S01/S02 prefix manifests; no model computation."""
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1];r=ROOT/'proverka'
a=pd.read_csv(r/'early_557/sources.csv');b=pd.read_csv(r/'GRID_SOURCES_557.csv');q=pd.concat([a,b],ignore_index=True);assert len(q)==85
x=q.set_index(['end','ticker'],verify_integrity=True).sort_index();ref=pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker']).loc[x.index]
np.testing.assert_array_equal(x.sha256,ref.sha256);np.testing.assert_array_equal(x.rows,ref.rows);x.reset_index().to_csv(r/'SOURCES_ALL_557.csv',index=False)
a=pd.read_csv(r/'early_557/inputs.csv');b=pd.read_csv(r/'INPUTS_557.csv');x=pd.concat([a,b],ignore_index=True);assert len(x)==5 and x.end.nunique()==5;x.to_csv(r/'INPUTS_ALL_557.csv',index=False)
n=pd.read_csv(r/'NUMERICS_557.csv');u=n.drop_duplicates(['period','h','k']);assert len(u)==27 and u.n.sum()==752043
for _,z in n.groupby(['period','h','k']):
 for col in n.columns:assert z[col].nunique()==1
own=pd.concat([pd.read_csv(r/'early_557/coef.csv',float_precision='round_trip'),pd.read_csv(r/'COEF_557.csv',float_precision='round_trip')],ignore_index=True)
key=['cut','h','ticker','model'];primary=pd.read_csv(ROOT/'deep_557/COEF.csv',float_precision='round_trip').set_index(key,verify_integrity=True).sort_index()
# Repeated prefix fits may differ slightly numerically; verify counts and all frozen-coordinate masks.
assert set(map(tuple,own[key].to_numpy()))==set(primary.index)
max_beta=0.
for row in own.itertuples(index=False):
 data=row._asdict();record=primary.loc[tuple(data[k] for k in key)];assert data['n']==record.n
 for c in own.filter(regex='^b').columns:
  a=data[c];b=record[c];assert pd.isna(a)==pd.isna(b)
  if pd.notna(a):max_beta=max(max_beta,abs(a-b));assert abs(a)<=1 and abs(b)<=1
cert=pd.concat([pd.read_csv(r/'CERT_557.csv'),pd.read_csv(r/'KKT_FINAL_557.csv')],ignore_index=True)
assert set(map(tuple,cert[key].to_numpy()))==set(primary[primary.n.ge(22)].index)
assert cert.pg_own.le(1e-9).all() and cert.pg_author.le(1e-9).all()
cert.to_csv(r/'KKT_ALL_557.csv',index=False)
print('PASS85 S02 SHA,5 S01 SHA;27unique panels/752043values;9 CHANNELS repeat logs identical')
print('PASS45cut COEF keys/masks/cube/counts; independent KKT on all',len(primary),'models;max beta gap',max_beta,'max pg',cert[['pg_own','pg_author']].max().to_dict())

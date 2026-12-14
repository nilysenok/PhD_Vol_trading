"""Numerical reproduction diagnostics only; never amend tolerances."""
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1]
r=ROOT/'proverka'
a=pd.read_csv(r/'INDEPENDENT_NUMERICS_546.csv');assert len(a)==216
B=a[a.col.eq('B')].sort_values(['period','h','k']);assert len(B)==27
B.to_csv(r/'INDEPENDENT_B_SUMMARY_546.csv',index=False)
rows=pd.read_csv(r/'INDEPENDENT_B_DIFFERENCES_546.csv')
assert len(rows)==int(B.exceed.sum())
assert rows.delta.gt(rows.limit).all()
allfields=a.groupby('col').agg(exceed=('exceed','sum'),maximum=('maximum','max'),max_excess=('max_excess','max'))
print(allfields.to_string())
print('B aggregate',int(B.n.sum()),'positions',int(B.exceed.sum()),'strict exceedances; max',B.maximum.max(),'max_excess',B.max_excess.max())
key=['end','cut','h','ticker','k','j']
x=pd.read_csv(r/'INDEPENDENT_PARAMS_546.csv').set_index(key).sort_index();y=pd.read_csv(ROOT/'precision_546/params.csv').set_index(key).reindex(x.index)
assert y.beta.notna().all()
delta=abs(x[['mean','std','beta']]-y[['mean','std','beta']]);delta.groupby(level='k').max().to_csv(r/'INDEPENDENT_PARAMETER_DIFFERENCES_546.csv')
print('Parameter maxima',delta.groupby(level='k').max().to_string())
solves=pd.read_csv(r/'INDEPENDENT_SOLVES_546.csv');assert solves.pg.le(2e-12).all()
print('Own joint solves',len(solves),'maxpg',solves.pg.max())
text=['# K549: numerical reproduction of independent optima','',
 'Original pointwise tolerance: rtol=1e-12, atol=1e-14.',
 'Every exceedance is retained; no criterion was changed.','',
 'period    h   k     n    fail   max_abs_B']
for row in B.itertuples():text.append(f'{row.period:8} {row.h:2} {row.k:3} {row.n:5} {row.exceed:6} {row.maximum:.3e}')
text+=['',f'B failures: {int(B.exceed.sum())} / {int(B.n.sum())}.',f'Maximum absolute B difference: {B.maximum.max():.17g}.',
 'Frozen replay uses independently checked primary parameters.',
 'Its complete original-threshold PASS is in CHECK_FROZEN_546.txt.',
 'The independent-optimizer FAIL is retained separately.']
(r/'NUMERICAL_REPRODUCTION_546.md').write_text('\n'.join(text)+'\n')

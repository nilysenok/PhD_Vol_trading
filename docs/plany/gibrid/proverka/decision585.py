"""Independent numerical early DECISION checks, K588."""
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[1]
read=lambda p:pd.read_csv(p,float_precision='round_trip')
v=read(R/'proverka/early_585/validation.csv').set_index(['branch','block','h','k']);c=read(R/'proverka/early_585/coef.csv');d=read(R/'proverka/ADMISSION_585.csv');parts=read(R/'proverka/early_585/decomposition.csv').set_index(['branch','h','rule'])
assert not d.passed.any() and d.full_quarters.max()==0 and d.T2019_quarters.max()==1
for year,total,rows in [('2016',4916,[(5,.001984,.003395,0),(22,.000078,.001489,0),(63,-.000419,.000991,8)]),('2018',13484,[(5,.006175,.005900,0),(22,.000113,-.000161,0),(63,-.002549,-.002823,1)])]:
 branch='full' if year=='2016' else 'T2019'
 for k,dt,dv,empty in rows:
  z=v.loc[(branch,year,22,k)];a=c[c.cut.eq(year+'-01-01')&c.h.eq(22)&c.k.eq(k)&c.model.eq('P')];cells=a[['b0','b1','b2','b3']]
  assert round(z.model-z.diagonal,6)==dt and round(z.model-z.unbounded,6)==dv
  assert cells.sum().sum()==total and cells.eq(0).sum().sum()==empty
  assert parts.loc[(branch,22,f'P{k}'),'personal']>parts.loc[(branch,22,'I'),'personal']
  print('PASS decision585',year,k,total,empty,flush=True)
a=v.loc[('full','2016',22,63)];assert a.model>a.unbounded and a.model>a.v0
print('PASS all early DECISION claims and 0/9 admission',flush=True)

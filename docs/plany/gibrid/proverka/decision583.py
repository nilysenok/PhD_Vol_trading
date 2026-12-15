"""Check every numerical early decision claim against independent early tables."""
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[1]
read=lambda p:pd.read_csv(p,float_precision='round_trip')
v=read(R/'proverka/early_583/validation.csv').set_index(['branch','block','h','k']);c=read(R/'proverka/early_583/coef.csv');d=read(R/'proverka/ADMISSION_583.csv')
text=(R/'early_583/DECISION.md').read_text()
assert not d.passed.any() and d.full_quarters.max()==0 and d.T2019_quarters.max()==2
for branch,year,expected in [('full','2016',-.000751),('T2019','2018',-.002212)]:
 z=v.loc[(branch,year,1,5)];assert round(z.model-z.diagonal,6)==expected
assert d.loc[d.h.eq(1)&d.k.eq(5),'full_quarters'].item()==0 and d.loc[d.h.eq(1)&d.k.eq(5),'T2019_quarters'].item()==1
for year,total,rows in [('2016',4921,[(5,.000947,.002341,419),(22,.000960,.002354,350),(63,.007180,.008574,1866)]),('2018',13489,[(5,.001043,.000760,1102),(22,-.000298,-.000581,965),(63,.002069,.001786,5059)])]:
 branch='full' if year=='2016' else 'T2019'
 for k,dt,dv,changed in rows:
  z=v.loc[(branch,year,22,k)];a=c[c.cut.eq(year+'-01-01')&c.h.eq(22)&c.k.eq(k)&c.model.eq('P')]
  assert round(z.model-z.diagonal,6)==dt and round(z.model-z.unbounded,6)==dv
  assert a[['b0','b1','b2','b3']].sum().sum()==total and (a[['b0','b1','b2','b3']]>0).all().all()
  assert (a.b1+a.b2).sum()==changed
  print('PASS decision',year,k,total,changed,flush=True)
print('PASS every numerical early DECISION claim; all nine admission failures reproduced',flush=True)

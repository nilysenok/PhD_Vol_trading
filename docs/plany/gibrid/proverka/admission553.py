"""K556 preregistered admission from independent EARLY aggregates only."""
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1]
v=pd.read_csv(ROOT/'proverka/early_553/validation.csv',dtype={'block':str},float_precision='round_trip')
d=pd.read_csv(ROOT/'proverka/early_553/diagnostics.csv',float_precision='round_trip')
p=pd.read_csv(ROOT/'proverka/early_553/decomposition.csv',float_precision='round_trip').set_index(['branch','h','rule'])
f=pd.read_csv(ROOT/'proverka/early_553/phase.csv',float_precision='round_trip').set_index(['branch','h'])
checks=[]
for h in (1,5,22):
 for k in (5,22,63):
  admitted=True
  for branch,year in [('full','2016'),('T2019','2018')]:
   z=v.loc[v.branch.eq(branch)&v.h.eq(h)&v.k.eq(k)]
   win=(z.model<z.control)&(z.model<z.v0)&(z.model<z.diagonal)&(z.model<z.unbounded)
   external=z.block.eq(year);quarters=int(win[~external].sum());total=int((~external).sum())
   diagnostic=d.loc[d.branch.eq(branch)&d.h.eq(h)&d.k.eq(k)]
   changed=int(diagnostic.changed.gt(0).sum());other=int(diagnostic.other.gt(0).sum())
   personal=p.loc[(branch,h,f'P{k}'),'personal']-p.loc[(branch,h,'I'),'personal']
   regret=float(f.loc[(branch,h),'regret'])
   eligible=bool(win[external].item()) and quarters>=.75*total and personal<0 and changed>=9 and other>=1 and (k!=5 or regret>0)
   admitted=admitted and eligible
   checks.append(dict(branch=branch,h=h,k=k,external=bool(win[external].item()),quarters=quarters,total=total,personal=personal,changed_names=changed,other_names=other,regret=regret,admit=eligible))
  assert not admitted
out=pd.DataFrame(checks);out.to_csv(ROOT/'proverka/ADMISSION_553.csv',index=False)
assert not out.external.any() and out.quarters.max()<=1
assert f.loc[('full',22),'active']==0 and f.loc[('full',22),'regret']>0 and f.loc[('T2019',22),'regret']<0
print(out.to_string(index=False));print('PASS: no pair admits; 18 external rows and162 control comparisons retained')

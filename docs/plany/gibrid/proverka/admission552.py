"""K552 independent registered admission from audited early outputs only."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
v=pd.read_csv(ROOT/'proverka/early_552/validation.csv',dtype={'block':str})
p=pd.read_csv(ROOT/'proverka/early_552/decomposition.csv').set_index(['branch','h','rule']).sort_index()
unbounded=pd.read_csv(ROOT/'proverka/early_552/unbounded.csv',dtype={'block':str}).rename(columns={'loss':'unbounded'})
v=v.merge(unbounded,on=['branch','block','h','k'],validate='one_to_one')
ray=pd.read_csv(ROOT/'proverka/early_552/ray.csv').set_index(['branch','h'])
d=pd.read_csv(ROOT/'proverka/early_552/diagnostics.csv')
for h in (1,5,22):
 for k in (5,22,63):
  both=True
  for branch,year in [('full','2016'),('T2019','2018')]:
   z=v[v.branch.eq(branch)&v.h.eq(h)&v.k.eq(k)]
   win=z.model.lt(z.control)&z.model.lt(z.v0)&z.model.lt(z.diagonal)&z.model.lt(z.unbounded)
   external=z.block.eq(year);quarters=int(win[~external].sum());total=int((~external).sum())
   private=bool(p.loc[(branch,h,f'P{k}'),'personal']<p.loc[(branch,h,'I'),'personal'])
   q=d[d.branch.eq(branch)&d.h.eq(h)&d.k.eq(k)]
   assert len(q)==17
   names=int(q.changed.gt(0).sum());extra=True
   if k==63:extra=bool(z.loc[external,'model'].item()<ray.loc[(branch,h),'q_norm'])
   passes=bool(win[external].item()) and quarters>=.75*total and private and names>=9 and extra
   both=both and passes
   print(branch,h,k,'external',bool(win[external].item()),'quarters',quarters,total,'personal',private,'changed_names',names,'P63<normalized',extra,'admit',passes)
  assert not both
print('PASS no h/k admits; four controls,personal,9changed names,and P63<normalized applied')

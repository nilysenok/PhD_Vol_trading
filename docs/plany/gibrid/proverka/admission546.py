"""K549 registered four-control early admission only."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
v=pd.read_csv(ROOT/'proverka/early_546/validation.csv',dtype={'block':str})
old=pd.read_csv(ROOT/'proverka/early_545/validation.csv',dtype={'block':str}).query('k==22').set_index(['branch','block','h'])
p=pd.read_csv(ROOT/'proverka/early_546/decomposition.csv').set_index(['branch','h','rule'])
for h in (1,5,22):
 for k in (5,22,63):
  admitted=True
  for branch,year in [('full','2016'),('T2019','2018')]:
   z=v.loc[v.branch.eq(branch)&v.h.eq(h)&v.k.eq(k)].copy()
   baseline=old.loc[[(branch,b,h) for b in z.block],'model'].to_numpy()
   win=(z.model<z.control)&(z.model<z.v0)&(z.model<z.diagonal)&(z.model<baseline)
   external=z.block.eq(year);quarters=int(win[~external].sum());total=int((~external).sum())
   private=p.loc[(branch,h,f'P{k}'),'personal']<p.loc[(branch,h,'I'),'personal']
   extra=True
   if k in (22,63):
    comparator=5 if k==22 else 22
    other=v.loc[v.branch.eq(branch)&v.block.eq(year)&v.h.eq(h)&v.k.eq(comparator)].model.item()
    extra=bool(z.loc[external,'model'].item()<other)
   eligible=bool(win[external].item()) and quarters>=.75*total and bool(private) and extra
   admitted=admitted and eligible
   print(branch,h,k,'external',bool(win[external].item()),'quarters',quarters,total,'personal',bool(private),'extra-variant-win',extra,'admit',eligible)
  assert not admitted
print('PASS no h/k admits; C,D,U,archived545P22,personal and joint/restricted variant criterion unchanged')
